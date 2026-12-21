"""Train and validate single-view or multi-view neural heads on CPU/GPU."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import DATA, Panel, SEEDS, WINDOW
from metrics import evaluate
from improve20.arch import neighbor_series
from improve20.extensions import prior_features
from neural_head.heads import MultiView

OUT = ROOT / "结果" / "neural_head"


def causal_prior_v2(panel):
    """Richer causal historical hazard features; at target j only outcomes < j are used."""
    T, Z = panel.r.shape
    state = panel.state
    prev_state = np.zeros_like(state)
    prev_state[1:] = state[:-1]
    onset = state & ~prev_state
    risk = ~prev_state
    risk[0] = False
    hour_arr = panel.time.hour.to_numpy()
    dow_arr = panel.time.dayofweek.to_numpy()
    cPon = np.cumsum(onset, axis=0)

    def rolling(k, j):
        return cPon[j - 1] if j - 1 - k < 0 else cPon[j - 1] - cPon[j - 1 - k]

    zone_exp = np.zeros(Z)
    zone_ev = np.zeros(Z)
    hour_exp = np.zeros((24, Z))
    hour_ev = np.zeros((24, Z))
    week_exp = np.zeros((168, Z))
    week_ev = np.zeros((168, Z))
    ema6 = np.zeros(Z)
    ema24 = np.zeros(Z)
    ema168 = np.zeros(Z)
    d6, d24, d168 = 0.5 ** (1 / 6), 0.5 ** (1 / 24), 0.5 ** (1 / 168)
    last = np.full(Z, -336.0)
    out = np.zeros((T, Z, 15), dtype=np.float32)
    for j in range(1, T):
        h = hour_arr[j]
        hw = 24 * dow_arr[j] + h
        pz = (zone_ev + 1) / (zone_exp + 168)
        ph = (hour_ev[h] + 24 * pz) / (hour_exp[h] + 24)
        pw = (week_ev[hw] + 8 * ph) / (week_exp[hw] + 8)
        out[j] = np.column_stack((
            np.log(pz), np.log(ph), np.log(pw),
            np.log1p(ema6), np.log1p(ema24), np.log1p(ema168),
            np.log1p(rolling(6, j)), np.log1p(rolling(24, j)),
            np.log1p(rolling(72, j)), np.log1p(rolling(168, j)),
            np.log1p(np.minimum(j - last, 336)) / 4,
            np.log1p(zone_ev) / 4, np.log1p(zone_exp) / 4,
            np.log1p(hour_ev[h]) / 4, np.log1p(week_ev[hw]) / 4,
        ))
        rj, hj = risk[j], onset[j]
        zone_exp += rj; zone_ev += hj
        hour_exp[h] += rj; hour_ev[h] += hj
        week_exp[hw] += rj; week_ev[hw] += hj
        ema6 = d6 * ema6 + hj
        ema24 = d24 * ema24 + hj
        ema168 = d168 * ema168 + hj
        last[hj] = j
    return out


def neighbor_weight_matrix(panel):
    import pandas as pd
    from data import DATA
    stations = pd.read_csv(DATA / "inf.csv")
    for coord in ("longitude", "latitude"):
        stations[coord] *= stations.charge_count
    sums = stations.groupby("TAZID")[["longitude", "latitude", "charge_count"]].sum().loc[panel.zones]
    centers = np.radians(sums[["longitude", "latitude"]].to_numpy() /
                         sums.charge_count.to_numpy()[:, None])
    lon, lat = centers.T
    dlon, dlat = lon[:, None] - lon, lat[:, None] - lat
    hav = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin(dlon / 2) ** 2
    dist = 2 * np.arcsin(np.sqrt(np.clip(hav, 0., 1.)))
    np.fill_diagonal(dist, np.inf)
    nearest = np.argsort(dist, axis=1, kind="stable")[:, :4]
    d = np.take_along_axis(dist, nearest, axis=1)
    w = np.exp(-(d / np.maximum(d[:, -1:], 1e-12)) ** 2)
    w /= w.sum(1, keepdims=True)
    W = np.zeros((panel.nz, panel.nz), dtype=np.float32)
    np.put_along_axis(W, nearest, w.astype(np.float32), axis=1)
    return W


class BatchSource:
    def __init__(self, panel, device, neigh_version="v1", prior_version="v1", use_tab=False,
                 use_sys=False, use_ext=False, ext_fit="dec", published_price=False):
        self.panel, self.device, self.neigh_version = panel, device, neigh_version
        self.prior_version = prior_version
        self.use_sys = use_sys
        self.ext = None
        self.ext_dim = 0
        self.tab = None
        self.tab_start = WINDOW * panel.nz
        self.tab_dim = 0
        if use_tab:
            from tabular import features as tab_features
            ids = np.arange(self.tab_start, len(panel.time) * panel.nz, dtype=np.int64)
            arr = tab_features(panel, ids)
            self.tab = torch.as_tensor(arr, device=device)
            self.tab_dim = arr.shape[1]
        if use_sys:
            r32 = panel.r.astype(np.float32)
            st32 = panel.state.astype(np.float32)
            city = r32.mean(axis=1)
            high_frac = st32.mean(axis=1)
            rising = np.r_[0., (r32[1:] - r32[:-1] >= .05).mean(axis=1)]
            tr = np.zeros_like(r32)
            tr[1:] = st32[1:] * (1 - st32[:-1])
            hourly_onsets = tr.sum(axis=1)

            def lag(x, k):
                y = np.zeros_like(x)
                y[k:] = x[:-k]
                return y

            city_feat = np.column_stack([
                lag(city, 1), lag(city - lag(city, 1), 1), lag(city - lag(city, 3), 1),
                lag(city - lag(city, 24), 1), lag(high_frac, 1), lag(rising, 1),
                lag(hourly_onsets, 1), lag(hourly_onsets, 24),
            ]).astype(np.float32)
            self.city_feat = torch.as_tensor(city_feat, device=device)
        r32 = panel.r.astype(np.float32)
        self.r = torch.as_tensor(r32, device=device)
        self.state = torch.as_tensor(panel.state, device=device)
        self.window = torch.as_tensor(r32.T, device=device).contiguous().unfold(1, WINDOW, 1)
        self.hour = torch.as_tensor(panel.time.hour.to_numpy(), device=device)
        self.dow = torch.as_tensor(panel.time.dayofweek.to_numpy(), device=device)
        if neigh_version == "v2":
            W = neighbor_weight_matrix(panel)
            state32 = panel.state.astype(np.float32)
            trans = np.zeros_like(state32)
            trans[1:] = state32[1:] * (1 - state32[:-1])
            self.nbr_rate = torch.as_tensor(r32 @ W.T, device=device)
            self.nbr_high = torch.as_tensor(state32 @ W.T, device=device)
            self.nbr_onset = torch.as_tensor(trans @ W.T, device=device)
            self.neigh_dim = 16
        else:
            self.neigh = torch.as_tensor(neighbor_series(panel), device=device)
            self.neigh_dim = 48
        if prior_version in ("v2", "v3", "v4"):
            base = causal_prior_v2(panel)
            if prior_version == "v3":
                T, Z = panel.r.shape
                state_np = panel.state
                lag_feats = []
                for d in range(1, 7):
                    rate = np.zeros((T, Z), dtype=np.float32)
                    rate[24 * d:] = panel.r[:-24 * d]
                    onset = np.zeros((T, Z), dtype=np.float32)
                    on_all = np.zeros_like(state_np)
                    on_all[1:] = state_np[1:] & ~state_np[:-1]
                    onset[24 * d:] = on_all[:-24 * d]
                    lag_feats.extend((rate, onset))
                base = np.concatenate([base, np.stack(lag_feats, axis=2)], axis=2).astype(np.float32)
                self.prior = torch.as_tensor(base, device=device)
                self.prior_dim = 27 + 8
            elif prior_version == "v4":
                info = pd.read_csv(DATA / "inf.csv")
                by_zone = info.groupby("TAZID")["charge_count"]
                cap = panel.capacity.astype(np.float64)
                max_share = by_zone.max().loc[panel.zones].to_numpy() / cap
                hhi = by_zone.apply(lambda s: (s ** 2).sum()).loc[panel.zones].to_numpy() / cap ** 2
                mean_size = cap / panel.stations
                static = np.column_stack([
                    np.log1p(panel.stations), max_share, hhi, np.log1p(mean_size),
                ]).astype(np.float32)
                T, Z = panel.r.shape
                static_full = np.broadcast_to(static[None, :, :], (T, Z, static.shape[1]))
                base = np.concatenate([base, static_full], axis=2).astype(np.float32)
                self.prior = torch.as_tensor(base, device=device)
                self.prior_dim = 19 + 8
            else:
                self.prior = torch.as_tensor(base, device=device)
                self.prior_dim = 15 + 8
        else:
            self.prior = torch.as_tensor(prior_features(panel).reshape(len(panel.time), panel.nz, 5), device=device)
            self.prior_dim = 5
        if use_ext:
            from tree_exp.features_ext import ExtFeatures
            start = WINDOW * panel.nz
            ids = np.arange(start, panel.r.size, dtype=np.int64)
            arr, _ = ExtFeatures(panel, published_price=published_price).build(ids, {"neural_ext"})
            # Do not reuse the old, all-period feature cache across folds.
            stop = {"dec": panel.bounds["train"][1],
                    "rolling": panel.time.get_loc("2022-11-01 00:00"),
                    "archive": len(panel.time)}[ext_fit]
            fit = arr[:stop * panel.nz - start]
            full = np.zeros((panel.r.size, arr.shape[1]), dtype=np.float32)
            full[ids] = (arr - fit.mean(0)) / (fit.std(0) + 1e-6)
            self.ext = torch.as_tensor(full.reshape(len(panel.time), panel.nz, -1), device=device)
            self.ext_dim = full.shape[1]
            self.prior_dim += self.ext_dim
        self.log_cap = torch.as_tensor(np.log1p(panel.capacity), device=device, dtype=torch.float32) / 5.0

    def batch(self, ids):
        ids_t = torch.as_tensor(ids, device=self.device)
        t, z = ids // self.panel.nz, ids % self.panel.nz
        t_t = torch.as_tensor(t, device=self.device)
        z_t = torch.as_tensor(z, device=self.device)
        x = self.window[z_t, t_t - WINDOW]
        hour = self.hour[t_t].float()
        dow = self.dow[t_t].float()
        time_f = torch.stack((torch.sin(2 * np.pi * hour / 24), torch.cos(2 * np.pi * hour / 24),
                              torch.sin(2 * np.pi * dow / 7), torch.cos(2 * np.pi * dow / 7),
                              (dow >= 5).float()), dim=1)
        if self.neigh_version == "v2":
            rate = [self.nbr_rate[t_t - lag, z_t] for lag in (1, 2, 3, 6, 12, 24)]
            ons = [self.nbr_onset[t_t - lag, z_t] for lag in (1, 2, 3)]
            cum6 = sum(self.nbr_onset[t_t - j, z_t] for j in range(1, 7))
            cum24 = cum6 + sum(self.nbr_onset[t_t - j, z_t] for j in range(7, 25))
            high1 = self.nbr_high[t_t - 1, z_t]
            delta1 = self.nbr_rate[t_t - 1, z_t] - self.nbr_rate[t_t - 2, z_t]
            delta24 = self.nbr_rate[t_t - 1, z_t] - self.nbr_rate[t_t - 24, z_t]
            diff_own = self.nbr_rate[t_t - 1, z_t] - self.r[t_t - 1, z_t]
            diff_high = high1 - self.state[t_t - 1, z_t].float()
            neigh_f = torch.stack((*rate, *ons, cum6, cum24, high1, delta1, delta24,
                                   diff_own, diff_high), dim=1)
        else:
            lags = t_t[:, None] - 24 + torch.arange(24, device=self.device)[None, :]
            nbr = self.neigh[lags, z_t[:, None]]
            neigh_f = torch.cat((nbr, nbr - x[:, -24:]), dim=1)
        prior_f = self.prior[t_t, z_t]
        if self.prior_version in ("v2", "v3", "v4"):
            prev_r = self.r[t_t - 1, z_t]
            delta1 = prev_r - self.r[t_t - 2, z_t]
            ctx = torch.stack((prev_r, delta1, self.log_cap[z_t],
                               time_f[:, 0], time_f[:, 1], time_f[:, 2], time_f[:, 3], time_f[:, 4]), dim=1)
            prior_f = torch.cat((prior_f, ctx), dim=1)
        if self.ext is not None:
            prior_f = torch.cat((prior_f, self.ext[t_t, z_t]), dim=1)
        tab_f = self.tab[ids_t - self.tab_start] if self.tab is not None else None
        high = self.state[t_t, z_t]
        prev = self.state[t_t - 1, z_t]
        onset = high & ~prev
        prev_r = self.r[t_t - 1, z_t]
        prev_delta = prev_r - self.r[t_t - 2, z_t]
        log_cap = self.log_cap[z_t]
        if self.use_sys:
            sys_f = torch.cat((self.city_feat[t_t], time_f,
                               torch.stack((prev_r, prev_delta, log_cap), dim=1)), dim=1)
        else:
            sys_f = None
        return x, time_f, neigh_f, prior_f, tab_f, sys_f, prev_r, log_cap, high, onset, prev


@torch.inference_mode()
def predict(model, src, ids, chunk=8192):
    model.eval()
    outs = []
    for first in range(0, len(ids), chunk):
        x, tf, nf, pf, tabf, sysf, pr, lc, _, _, _ = src.batch(ids[first:first + chunk])
        combined, _, _ = model(x, tf, nf, pf, pr, lc, tabf, sysf)
        outs.append(combined.cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


PRESETS = {
    "d00": (False, False, False, False),
    "all": (True, True, True, False),
    "gated": (True, True, True, True),
    "noprior": (True, True, False, False),
}


def run(args):
    if args.archive_scale and not (args.published_price and args.output_dir):
        raise ValueError("Archive replay requires --published-price and a separate --output-dir")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 100)
    device = torch.device(args.device)
    panel = Panel()
    src = BatchSource(panel, device, args.neigh_version, args.prior_version, args.tab_head, args.sys_head,
                      args.ext_head, ext_fit="archive" if args.archive_scale else args.split,
                      published_price=args.published_price)
    if args.variant in PRESETS:
        use_time, use_neigh, use_prior, gate = PRESETS[args.variant]
    else:
        use_time, use_neigh, use_prior, gate = bool(args.time), bool(args.neigh), bool(args.prior), bool(args.gate)
    model = MultiView(use_time=use_time, use_neigh=use_neigh, use_prior=use_prior,
                      aux_weight=args.aux, gate_combine=gate,
                      neigh_mask_below=args.neigh_mask_below,
                      neigh_dim=src.neigh_dim, aux_onset=args.aux_onset,
                      prior_dim=src.prior_dim, local_ctx=args.local_ctx,
                      use_conv=args.conv_head, main_onset=args.main_onset,
                      use_tab=args.tab_head, tab_dim=src.tab_dim or 30,
                      use_sys=args.sys_head, sys_dim=16,
                      abrupt_boost=args.abrupt_boost,
                      hard_k=args.hard_k, hard_weight=args.hard_weight,
                      use_gru=args.gru_head, prior_hidden=args.prior_hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.eta_min) if args.cosine else None
    if args.split == "rolling":
        nov = panel.time.get_loc("2022-11-01 00:00")
        dec = panel.time.get_loc("2022-12-01 00:00")
        tr = np.arange(WINDOW * panel.nz, nov * panel.nz)
        va = np.arange(nov * panel.nz, dec * panel.nz)
    else:
        tr, va = panel.ids("train"), panel.ids("val")
    tr_t = torch.as_tensor(tr, device=device)
    prev_va = panel.targets(va)[2]
    best, trace, selected_epoch = None, [], 0
    out_dir = args.output_dir or OUT / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_nov" if args.split == "rolling" else ""
    if args.name:
        name = f"{args.name}_{args.seed}{suffix}"
        stem = f"{args.name}_{args.seed}"
    else:
        tag = "".join(k for k, v in (("t", use_time), ("n", use_neigh), ("p", use_prior), ("g", gate)) if v) or "local"
        name = f"{tag}_aux{args.aux:g}_{args.seed}{suffix}"
        stem = f"{tag}_aux{args.aux:g}_{args.seed}"
    t0 = time.monotonic()
    day_rows = 24 * panel.nz
    if args.day_batch:
        assert len(tr) % day_rows == 0
        day_ids = tr.reshape(-1, day_rows)
    n_batches = int(np.ceil(len(tr) / args.batch))
    hours_all = np.arange(tr[0] // panel.nz, tr[-1] // panel.nz + 1)
    lw_rng = np.random.default_rng(args.seed + 300)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        if args.listwise_weight > 0:
            g_h, g_z = args.listwise_hours, args.listwise_zones
            for _ in range(n_batches):
                hs = lw_rng.choice(hours_all, g_h, replace=True)
                zones = np.stack([lw_rng.choice(panel.nz, g_z, replace=False) for _ in range(g_h)])
                ids_np = (hs[:, None] * panel.nz + zones).reshape(-1)
                x, tf, nf, pf, tabf, sysf, pr, lc, high, onset, prev = src.batch(ids_np)
                opt.zero_grad(set_to_none=True)
                combined, logits, _ = model(x, tf, nf, pf, pr, lc, tabf, sysf)
                loss = model.loss(combined, logits, high, onset, prev, pr)
                # listwise softmax ranking inside each sampled hour (eligible normal rows only)
                rank_terms = []
                for g in range(g_h):
                    sl = slice(g * g_z, (g + 1) * g_z)
                    s = combined[sl]
                    y = high[sl].float()
                    elig = ~prev[sl]
                    if elig.sum() < 2:
                        continue
                    s_e, y_e = s[elig], y[elig]
                    if y_e.sum() == 0 or y_e.sum() == len(y_e):
                        continue
                    logz = torch.logsumexp(s_e / args.listwise_tau, dim=0)
                    pos = s_e[y_e.bool()].mean() / args.listwise_tau
                    rank_terms.append(logz - pos)
                if rank_terms:
                    loss = loss + args.listwise_weight * torch.stack(rank_terms).mean()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(ids_np)
        elif args.day_batch:
            day_order = torch.randperm(len(day_ids), generator=rng)
            for d_idx in day_order.tolist():
                ids_np = day_ids[d_idx]
                x, tf, nf, pf, tabf, sysf, pr, lc, high, onset, prev = src.batch(ids_np)
                opt.zero_grad(set_to_none=True)
                combined, logits, _ = model(x, tf, nf, pf, pr, lc, tabf, sysf)
                loss = model.loss(combined, logits, high, onset, prev, pr)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(ids_np)
        else:
            order = torch.randperm(len(tr_t), generator=rng).to(device)
            for batch_ids in order.split(args.batch):
                ids_np = batch_ids.cpu().numpy()
                x, tf, nf, pf, tabf, sysf, pr, lc, high, onset, prev = src.batch(ids_np)
                opt.zero_grad(set_to_none=True)
                combined, logits, _ = model(x, tf, nf, pf, pr, lc, tabf, sysf)
                loss = model.loss(combined, logits, high, onset, prev, pr)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(ids_np)
        if scheduler is not None:
            scheduler.step()
        score = predict(model, src, va)
        gated = np.where(prev_va, -1e20, score)
        met = evaluate(panel, va, gated)
        key = (met["hits"], met["onset_ap"], met["precision"])
        trace.append(dict(epoch=epoch, loss=total / len(tr_t), **{k: met[k] for k in
                                                                 ("hits", "onset_ap", "precision", "recall")}))
        stamp = ""
        if best is None or key > best:
            best, selected_epoch = key, epoch
            torch.save(model.state_dict(), out_dir / f"{name}.pt")
            np.save(out_dir / f"{name}_val.npy", gated.astype(np.float32))
            stamp = " *"
        weights = {n: float(w) for n, w in zip(model.names, nn.functional.softplus(model.weights).detach().cpu())}
        print(f"{name} ep{epoch} loss={total/len(tr_t):.4f} hits={met['hits']} "
              f"onset_ap={met['onset_ap']:.4f} prec={met['precision']:.4f} "
              f"elapsed={time.monotonic()-t0:.0f}s{stamp}", flush=True)
    meta = dict(published_price=args.published_price, ext_fit="archive" if args.archive_scale else args.split,
                variant=args.variant, seed=args.seed, split=args.split, aux=args.aux, lr=args.lr, wd=args.wd,
                n_train=len(tr), n_val=len(va),
                epochs=args.epochs, best_epoch=selected_epoch,
                selected=dict(zip(("hits", "onset_ap", "precision"), map(float, best))),
                branch_weights={n: float(w) for n, w in zip(model.names, nn.functional.softplus(model.weights).detach().cpu())},
                params=sum(p.numel() for p in model.parameters()), elapsed=time.monotonic() - t0,
                trace=trace)
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    # Save the selected checkpoint's combined score and every head logit on validation.
    state = torch.load(out_dir / f"{name}.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    all_logits, combined_all = {}, []
    with torch.inference_mode():
        for first in range(0, len(va), 8192):
            sel = va[first:first + 8192]
            x, tf, nf, pf, tabf, sysf, pr, lc, _, _, _ = src.batch(sel)
            combined, logits, _ = model(x, tf, nf, pf, pr, lc, tabf, sysf)
            combined_all.append(combined.cpu().numpy())
            for k, v in logits.items():
                all_logits.setdefault(k, []).append(v.cpu().numpy())
    np.save(out_dir / f"{name}_combined_val.npy", np.concatenate(combined_all).astype(np.float32))
    for k, v in all_logits.items():
        np.save(out_dir / f"{name}_head_{k}_val.npy", np.concatenate(v).astype(np.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("d00", "all", "gated", "noprior", "custom"), default="d00")
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--neigh", type=int, default=0)
    ap.add_argument("--prior", type=int, default=0)
    ap.add_argument("--gate", type=int, default=0)
    ap.add_argument("--name", type=str, default="")
    ap.add_argument("--split", choices=("dec", "rolling"), default="dec")
    ap.add_argument("--neigh-mask-below", type=float, default=None)
    ap.add_argument("--neigh-version", choices=("v1", "v2"), default="v1")
    ap.add_argument("--prior-version", choices=("v1", "v2", "v3", "v4"), default="v1")
    ap.add_argument("--aux-onset", action="store_true")
    ap.add_argument("--local-ctx", action="store_true")
    ap.add_argument("--conv-head", action="store_true")
    ap.add_argument("--gru-head", action="store_true")
    ap.add_argument("--tab-head", action="store_true")
    ap.add_argument("--sys-head", action="store_true")
    ap.add_argument("--published-price", action="store_true")
    ap.add_argument("--archive-scale", action="store_true",
                    help="Only for reproducing ADR-024: use all-period external moments")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--ext-head", action="store_true")
    ap.add_argument("--prior-hidden", type=int, default=16)

    ap.add_argument("--abrupt-boost", type=float, default=1.0)
    ap.add_argument("--day-batch", action="store_true")
    ap.add_argument("--hard-k", type=int, default=0)
    ap.add_argument("--hard-weight", type=float, default=1.0)
    ap.add_argument("--listwise-weight", type=float, default=0.0)
    ap.add_argument("--listwise-tau", type=float, default=1.0)
    ap.add_argument("--listwise-hours", type=int, default=4)
    ap.add_argument("--listwise-zones", type=int, default=256)
    ap.add_argument("--main-onset", action="store_true")
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--eta-min", type=float, default=0.0001)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--wd", type=float, default=0.001)
    ap.add_argument("--aux", type=float, default=0.3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    run(ap.parse_args())

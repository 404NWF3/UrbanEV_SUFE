"""Last local-data checks: station-level proximity graph, causal reconstruction info, holidays."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import DATA, Panel
from improve20.extensions import prior_features

OUT = ROOT / "结果" / "neural_head" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def haversine_km(lon1, lat1, lon2, lat2):
    dlon = lon1[:, None] - lon2[None, :]
    dlat = lat1[:, None] - lat2[None, :]
    hav = np.sin(dlat / 2) ** 2 + np.cos(lat1[:, None]) * np.cos(lat2[None, :]) * np.sin(dlon / 2) ** 2
    return 2 * np.arcsin(np.sqrt(np.clip(hav, 0., 1.))) * 6371.0


def station_graph(panel, info, sigma_km):
    coords = np.radians(info[["longitude", "latitude"]].to_numpy())
    lon, lat = coords.T
    d = haversine_km(lon, lat, lon, lat)
    zone_idx = np.searchsorted(panel.zones, info.TAZID.to_numpy())
    charge = info.charge_count.to_numpy(dtype=np.float64)
    W = np.zeros((panel.nz, panel.nz), dtype=np.float64)
    for i in range(len(info)):
        js = np.flatnonzero((d[i] > 0) & (d[i] <= 3 * sigma_km))
        for j in js:
            zi, zj = zone_idx[i], zone_idx[j]
            if zi != zj:
                W[zi, zj] += charge[j] * np.exp(-(d[i, j] / sigma_km) ** 2)
    rows = W.sum(1)
    empty = rows == 0
    if empty.any():
        # fallback: nearest zone by station distance
        for zi in np.flatnonzero(empty):
            st_i = np.flatnonzero(zone_idx == zi)
            dd = d[st_i].min(axis=0)
            dd[zone_idx == zi] = np.inf
            zj = int(zone_idx[np.argmin(dd)])
            W[zi, zj] = 1.0
        rows = W.sum(1)
    return (W / rows[:, None]).astype(np.float32)


def within_hour_auc(groups, y, x):
    vals, wts = [], []
    for g in np.unique(groups):
        m = groups == g
        yy = y[m]
        pos = yy.sum()
        if pos == 0 or pos == len(yy) or np.std(x[m]) == 0:
            continue
        vals.append(roc_auc_score(yy, x[m]) * pos)
        wts.append(pos)
    return float(np.sum(vals) / np.sum(wts)) if wts else np.nan


def demean(x, keys):
    arr = np.asarray(x, dtype=np.float64)
    one = arr.ndim == 1
    if one:
        arr = arr[:, None]
    out = arr - pd.DataFrame(arr).groupby(keys).transform("mean").to_numpy()
    return out[:, 0] if one else out


def main():
    panel = Panel()
    info = pd.read_csv(DATA / "inf.csv")
    r = panel.r.astype(np.float32)
    state = panel.state
    prev_state = np.zeros_like(state)
    prev_state[1:] = state[:-1]
    onset = (state & ~prev_state).astype(np.float32)
    prior = prior_features(panel)
    log_cap, log_st = np.log1p(panel.capacity), np.log1p(panel.stations)
    nov = panel.time.get_loc("2022-11-01 00:00")
    dec = panel.time.get_loc("2022-12-01 00:00")
    splits = {"rolling": np.arange(nov * panel.nz, dec * panel.nz), "val": panel.ids("val")}
    graphs = {f"station_{s:g}km": station_graph(panel, info, s) for s in (1.0, 2.0, 4.0)}
    rows_auc, rows_ols = [], []
    for split, ids in splits.items():
        prev = panel.targets(ids)[2]
        normal = ~prev
        ids_n = ids[normal]
        t, z = np.divmod(ids_n, panel.nz)
        y = onset[t, z]
        own_feats = np.column_stack((r[t - 1, z], r[t - 1, z] - r[t - 2, z],
                                     np.mean([r[t - k, z] for k in range(1, 25)], axis=0),
                                     log_cap[z], log_st[z],
                                     prior[t, z, 0], prior[t, z, 1], prior[t, z, 2],
                                     prior[t, z, 3], prior[t, z, 4])).astype(np.float32)
        yd = demean(y, t)[:, None]
        Xd = demean(own_feats, t)
        for gname, W in graphs.items():
            n_rate = r @ W.T
            n_onset = onset @ W.T
            n_high = state.astype(np.float32) @ W.T
            feats = {
                "n_onset_1": n_onset[t - 1, z],
                "n_onset_2": n_onset[t - 2, z],
                "n_onset_sum3": n_onset[t - 1, z] + n_onset[t - 2, z] + n_onset[t - 3, z],
                "n_rate_1": n_rate[t - 1, z],
                "n_delta_1": n_rate[t - 1, z] - n_rate[t - 2, z],
                "n_high_1": n_high[t - 1, z],
                "n_onset_concurrent": n_onset[t, z],
            }
            for fname, f in feats.items():
                auc = within_hour_auc(t, y, f)
                rows_auc.append(dict(split=split, graph=gname, feature=fname, within_hour_auc=auc))
                if fname in ("n_onset_1", "n_delta_1", "n_high_1", "n_onset_sum3", "n_onset_concurrent"):
                    fd = demean(f.astype(np.float64), t)[:, None]
                    X = np.hstack((Xd, fd))
                    beta, *_ = np.linalg.lstsq(X, yd, rcond=None)
                    resid = yd - X @ beta
                    XtX_inv = np.linalg.pinv(X.T @ X)
                    score_g = pd.DataFrame(X * resid).groupby(t).sum().to_numpy()
                    var = XtX_inv @ (score_g.T @ score_g) @ XtX_inv
                    se = np.sqrt(np.maximum(np.diag(var), 0))
                    bf = float(beta[-1, 0])
                    rows_ols.append(dict(split=split, graph=gname, feature=fname,
                                         coef_per_sd=float(bf * np.std(f)),
                                         t_cluster=float(bf / se[-1]) if se[-1] > 0 else np.nan))
    pd.DataFrame(rows_auc).to_csv(OUT / "station_graph_auc.csv", index=False)
    pd.DataFrame(rows_ols).to_csv(OUT / "station_graph_ols.csv", index=False)
    print("Station graph within-hour UC (Dec val):")
    print(pd.DataFrame(rows_auc).query("split=='val'").pivot(
        index="feature", columns="graph", values="within_hour_auc").round(3).to_string())
    print("\nStation graph OLS with own controls + hour FE:")
    print(pd.DataFrame(rows_ols).round(4).to_string(index=False))

    # Causal reconstruction coverage/exactness diagnostics.
    with np.load(DATA / "causal_hourly.npz") as f:
        busy, exact, zones = f["busy"], f["exact"], f["zones"]
    assert np.array_equal(zones, panel.zones)
    causal_r = busy / panel.capacity[None, :]
    known = np.isfinite(causal_r)
    rows = []
    for split, ids in splits.items():
        prev = panel.targets(ids)[2]
        normal = ~prev
        ids_n = ids[normal]
        t, z = np.divmod(ids_n, panel.nz)
        y = onset[t, z]
        k_prev = known[t - 1, z]
        e_prev = exact[t - 1, z]
        dif = np.abs(causal_r[t - 1, z][k_prev] - r[t - 1, z][k_prev])
        rows.append(dict(split=split, n=int(len(ids_n)), known_prev=float(k_prev.mean()),
                         exact_prev=float(e_prev.mean()),
                         onset_rate_exact=float(y[e_prev].mean()) if e_prev.any() else np.nan,
                         onset_rate_nonexact=float(y[~e_prev].mean()) if (~e_prev).any() else np.nan,
                         rate_mae_known=float(dif.mean()) if len(dif) else np.nan))
    pd.DataFrame(rows).to_csv(OUT / "causal_coverage_val.csv", index=False)
    print("\nCausal reconstruction stats:")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # Holiday onset rates (validation/test dates).
    rows = []
    dates = panel.time.floor("D")
    for split, ids in splits.items():
        prev = panel.targets(ids)[2]
        ids_n = ids[~prev]
        t, z = np.divmod(ids_n, panel.nz)
        y = onset[t, z]
        df = pd.DataFrame({"date": dates[t].strftime("%Y-%m-%d"), "y": y}).groupby("date")["y"].agg(
            ["size", "sum", "mean"])
        for d in ("2022-12-31", "2023-01-01", "2023-01-21", "2023-01-22", "2023-01-23"):
            if d in df.index:
                rows.append(dict(split=split, date=d, n=int(df.loc[d, "size"]),
                                 onsets=int(df.loc[d, "sum"]), rate=float(df.loc[d, "mean"])))
        rows.append(dict(split=split, date="period_mean", n=int(df["size"].sum()),
                         onsets=int(df["sum"].sum()), rate=float(df["sum"].sum() / df["size"].sum())))
    pd.DataFrame(rows).to_csv(OUT / "holiday_rates.csv", index=False)
    print("\nHoliday stats:")
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()

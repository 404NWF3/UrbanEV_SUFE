"""Confound-controlled spatial signal diagnostics: does neighbour information predict own onset
within the same target hour, after controlling own history and hour fixed effects?
"""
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


def zone_centers(panel):
    st = pd.read_csv(DATA / "inf.csv")
    for c in ("longitude", "latitude"):
        st[c] *= st.charge_count
    sums = st.groupby("TAZID")[["longitude", "latitude", "charge_count"]].sum().loc[panel.zones]
    return np.radians(sums[["longitude", "latitude"]].to_numpy() / sums.charge_count.to_numpy()[:, None])


def haversine(centers):
    lon, lat = centers.T
    dlon, dlat = lon[:, None] - lon, lat[:, None] - lat
    hav = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin(dlon / 2) ** 2
    d = 2 * np.arcsin(np.sqrt(np.clip(hav, 0., 1.)))
    np.fill_diagonal(d, np.inf)
    return d


def weight_matrix(dist, mode, k=4, radius_km=5.0):
    if mode == "knn":
        nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
        d = np.take_along_axis(dist, nearest, axis=1)
        w = np.exp(-(d / np.maximum(d[:, -1:], 1e-12)) ** 2)
        w /= w.sum(1, keepdims=True)
        W = np.zeros((dist.shape[0], dist.shape[0]), dtype=np.float32)
        np.put_along_axis(W, nearest, w.astype(np.float32), axis=1)
        return W
    # radius graph
    km = dist * 6371.0
    mask = km <= radius_km
    w = np.where(mask, np.exp(-(km / radius_km) ** 2).astype(np.float32), 0.0)
    rows = w.sum(1)
    empty = rows == 0
    if empty.any():
        nearest = np.argmin(dist[empty], axis=1)
        w[empty, nearest] = 1.0
        rows = w.sum(1)
    return (w / rows[:, None]).astype(np.float32)


def within_hour_auc(groups, y, x):
    vals, wts = [], []
    for g in np.unique(groups):
        m = groups == g
        yy = y[m]
        pos = yy.sum()
        if pos == 0 or pos == len(yy):
            continue
        xx = x[m]
        if np.std(xx) == 0:
            continue
        vals.append(roc_auc_score(yy, xx) * pos)
        wts.append(pos)
    if not wts:
        return np.nan
    return float(np.sum(vals) / np.sum(wts))


def main():
    panel = Panel()
    r = panel.r.astype(np.float32)
    state = panel.state
    prev_state = np.zeros_like(state)
    prev_state[1:] = state[:-1]
    onset = (state & ~prev_state).astype(np.float32)
    centers = zone_centers(panel)
    dist = haversine(centers)
    graphs = {
        "k1": weight_matrix(dist, "knn", k=1),
        "k2": weight_matrix(dist, "knn", k=2),
        "k4": weight_matrix(dist, "knn", k=4),
        "k8": weight_matrix(dist, "knn", k=8),
        "r3km": weight_matrix(dist, "radius", radius_km=3.0),
        "r5km": weight_matrix(dist, "radius", radius_km=5.0),
        "r10km": weight_matrix(dist, "radius", radius_km=10.0),
    }
    prior = prior_features(panel)
    splits = {}
    nov = panel.time.get_loc("2022-11-01 00:00")
    dec = panel.time.get_loc("2022-12-01 00:00")
    splits["rolling"] = (np.arange(nov * panel.nz, dec * panel.nz), 0)
    splits["val"] = (panel.ids("val"), 1)
    log_cap = np.log1p(panel.capacity)
    log_st = np.log1p(panel.stations)

    rows_auc, rows_lift, rows_ols, rows_ols_low = [], [], [], []
    for split, (ids, _) in splits.items():
        prev = panel.targets(ids)[2]
        normal = ~prev
        ids_n = ids[normal]
        t, z = np.divmod(ids_n, panel.nz)
        y = onset[t, z]
        hour_key = t
        own_prev = r[t - 1, z]
        own_delta = r[t - 1, z] - r[t - 2, z]
        own_mean24 = np.mean([r[t - k, z] for k in range(1, 25)], axis=0)
        own_feats = np.column_stack((own_prev, own_delta, own_mean24, log_cap[z], log_st[z],
                                     prior[t, z, 0], prior[t, z, 1], prior[t, z, 2],
                                     prior[t, z, 3], prior[t, z, 4])).astype(np.float32)
        # time-demean all controls and y
        def demean(x):
            arr = np.asarray(x, dtype=np.float64)
            one_dim = arr.ndim == 1
            if one_dim:
                arr = arr[:, None]
            out = arr - pd.DataFrame(arr).groupby(hour_key).transform("mean").to_numpy()
            return out[:, 0] if one_dim else out
        yd = demean(y)[:, None]
        Xd = demean(own_feats)
        for gname, W in graphs.items():
            n_rate = (r @ W.T)
            n_onset = (onset @ W.T)
            n_high = (state.astype(np.float32) @ W.T)
            feats = {
                "n_onset_1": n_onset[t - 1, z],
                "n_onset_2": n_onset[t - 2, z],
                "n_onset_3": n_onset[t - 3, z],
                "n_onset_sum3": n_onset[t - 1, z] + n_onset[t - 2, z] + n_onset[t - 3, z],
                "n_rate_1": n_rate[t - 1, z],
                "n_delta_1": n_rate[t - 1, z] - n_rate[t - 2, z],
                "n_delta_3": n_rate[t - 1, z] - n_rate[t - 4, z],
                "n_high_1": n_high[t - 1, z],
                "diff_own_rate": n_rate[t - 1, z] - r[t - 1, z],
                "n_onset_concurrent": n_onset[t, z],
            }
            for fname, f in feats.items():
                auc = within_hour_auc(hour_key, y, f)
                rows_auc.append(dict(split=split, graph=gname, feature=fname,
                                     within_hour_auc=auc))
                if fname in ("n_onset_1", "n_delta_1", "n_high_1", "n_onset_concurrent") and gname in ("k1", "k4", "r5km"):
                    fd = demean(f.astype(np.float64))[:, None]
                    X = np.hstack((Xd, fd))
                    beta, *_ = np.linalg.lstsq(X, yd, rcond=None)
                    resid = yd - X @ beta
                    # cluster-robust variance by target hour
                    XtX_inv = np.linalg.pinv(X.T @ X)
                    score_g = pd.DataFrame(X * resid).groupby(hour_key).sum().to_numpy()
                    meat = score_g.T @ score_g
                    var = XtX_inv @ meat @ XtX_inv
                    se = np.sqrt(np.maximum(np.diag(var), 0))
                    beta_f = float(beta[-1, 0])
                    tstat = beta_f / se[-1] if se[-1] > 0 else np.nan
                    rows_ols.append(dict(split=split, graph=gname, feature=fname,
                                         coef_per_sd=float(beta_f * np.std(f)),
                                         t_cluster=float(tstat),
                                         r2_full_partial=float(np.var(Xd @ beta[:-1, :]) if False else np.nan)))
                # simple within-hour & own-level-bin top-bottom lift (only selected features)
                if fname in ("n_onset_1", "n_delta_1", "n_high_1") and gname in ("k4", "r5km"):
                    q = np.quantile(f, [.33, .67])
                    for label, mask in (("low", f <= q[0]), ("high", f > q[1])):
                        rows_lift.append(dict(split=split, graph=gname, feature=fname, group=label,
                                              n=int(mask.sum()), onsets=int(y[mask].sum()),
                                              rate=float(y[mask].mean())))
        # low own-level subset regression: does neighbour lag matter where own level < 0.4?
        low = own_prev < .4
        if low.sum() > 1000:
            tl = hour_key[low]
            for gname in ("k4", "r5km"):
                W = graphs[gname]
                n_rate = (r @ W.T)
                n_onset = (onset @ W.T)
                n_high = (state.astype(np.float32) @ W.T)
                fd_dict = {
                    "n_onset_1": n_onset[t - 1, z],
                    "n_onset_sum3": n_onset[t - 1, z] + n_onset[t - 2, z] + n_onset[t - 3, z],
                    "n_delta_1": n_rate[t - 1, z] - n_rate[t - 2, z],
                    "n_high_1": n_high[t - 1, z],
                }
                def demean_sub(x, keys):
                    arr = np.asarray(x, dtype=np.float64)
                    one_dim = arr.ndim == 1
                    if one_dim:
                        arr = arr[:, None]
                    out = arr - pd.DataFrame(arr).groupby(keys).transform("mean").to_numpy()
                    return out[:, 0] if one_dim else out
                yd_l = demean_sub(y[low], tl)[:, None]
                Xd_l = demean_sub(own_feats[low], tl)
                for fname, f in fd_dict.items():
                    fd = demean_sub(f[low], tl)[:, None]
                    Xl = np.hstack((Xd_l, fd))
                    beta, *_ = np.linalg.lstsq(Xl, yd_l, rcond=None)
                    resid = yd_l - Xl @ beta
                    XtX_inv = np.linalg.pinv(Xl.T @ Xl)
                    score_g = pd.DataFrame(Xl * resid).groupby(tl).sum().to_numpy()
                    var = XtX_inv @ (score_g.T @ score_g) @ XtX_inv
                    se = np.sqrt(np.maximum(np.diag(var), 0))
                    beta_f = float(beta[-1, 0])
                    rows_ols_low.append(dict(split=split, graph=gname, feature=fname,
                                             n=int(low.sum()), coef_per_sd=float(beta_f * np.std(f[low])),
                                             t_cluster=float(beta_f / se[-1]) if se[-1] > 0 else np.nan))
    auc_df = pd.DataFrame(rows_auc)
    auc_df.to_csv(OUT / "spatial_within_hour_auc.csv", index=False)
    pd.DataFrame(rows_lift).to_csv(OUT / "spatial_lift.csv", index=False)
    pd.DataFrame(rows_ols).to_csv(OUT / "spatial_within_ols.csv", index=False)
    pd.DataFrame(rows_ols_low).to_csv(OUT / "spatial_within_ols_low.csv", index=False)
    print("Within-hour AUC (Dec val):")
    print(auc_df[auc_df.split == "val"].pivot(index="feature", columns="graph", values="within_hour_auc").round(3).to_string())
    print("\nWithin-hour AUC (Nov rolling):")
    print(auc_df[auc_df.split == "rolling"].pivot(index="feature", columns="graph", values="within_hour_auc").round(3).to_string())
    print("\nWithin-hour OLS with own controls + hour FE (Dec val):")
    print(pd.DataFrame(rows_ols).query("split=='val'").round(4).to_string(index=False))
    print("\nWithin-hour OLS with own controls + hour FE (Nov rolling):")
    print(pd.DataFrame(rows_ols).query("split=='rolling'").round(4).to_string(index=False))
    print("\nLow own-level (<0.4) subset OLS:")
    print(pd.DataFrame(rows_ols_low).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

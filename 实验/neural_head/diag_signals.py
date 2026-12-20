"""Diagnose whether neighbour and calendar signals add information beyond own history."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel
from improve20.arch import neighbor_series
from metrics import evaluate

OUT = ROOT / "结果" / "neural_head"
OUT.mkdir(parents=True, exist_ok=True)


def features(panel, ids, neigh):
    r = panel.r.astype(np.float32)
    hour = panel.time.hour.to_numpy()
    dow = panel.time.dayofweek.to_numpy()
    city = r.mean(axis=1)
    city24 = pd.Series(city).rolling(24).mean().to_numpy()
    own_all, cal_all, neigh_all, city_all = [], [], [], []
    for first in range(0, len(ids), 32768):
        sel = ids[first:first + 32768]
        t, z = np.divmod(sel, panel.nz)

        def win(k, offset=1):
            idx = t[:, None] - offset - np.arange(k)[None, :]
            return r[idx, z[:, None]]

        w24 = win(24)
        own_all.append(np.column_stack([
            r[t - 1, z], r[t - 2, z], r[t - 1, z] - r[t - 2, z],
            w24.mean(1), w24.std(1), win(168).mean(1),
            r[t - 1, z] - w24.mean(1),
        ]).astype(np.float32))
        cal_all.append(np.column_stack([
            np.sin(2 * np.pi * hour[t] / 24), np.cos(2 * np.pi * hour[t] / 24),
            np.sin(2 * np.pi * dow[t] / 7), np.cos(2 * np.pi * dow[t] / 7),
            (dow[t] >= 5).astype(np.float32),
        ]).astype(np.float32))
        n_prev = neigh[t - 1, z]
        n_prev2 = neigh[t - 2, z]
        n_prev4 = neigh[t - 4, z]
        n_prev24 = neigh[t - 24, z]
        n_max6 = neigh[t[:, None] - 1 - np.arange(6)[None, :], z[:, None]].max(1)
        neigh_all.append(np.column_stack([
            n_prev, n_prev - n_prev2, n_prev - n_prev4, n_prev24, n_max6,
            n_prev - n_prev24,
        ]).astype(np.float32))
        city_all.append(np.column_stack([
            city[t - 1], city[t - 1] - city[t - 2], city24[t - 1],
        ]).astype(np.float32))
    return (np.vstack(own_all), np.vstack(cal_all), np.vstack(neigh_all), np.vstack(city_all))


def main():
    panel = Panel()
    neigh = neighbor_series(panel).astype(np.float32)
    tr, va = panel.ids("train"), panel.ids("val")
    Xtr = features(panel, tr, neigh)
    Xva = features(panel, va, neigh)
    ytr_onset = panel.targets(tr)[1] & ~panel.targets(tr)[2]
    yva_prev = panel.targets(va)[2]
    yva_onset = panel.targets(va)[1] & ~yva_prev

    # 1) Stratified lift of neighbour signal within own-level bins (validation).
    own_va = Xva[0]
    neigh_chg = Xva[2][:, 0] - Xva[2][:, 1]  # neighbour level minus its one-hour change
    rows = []
    bins = [0, .2, .4, .6, .8]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (own_va[:, 0] >= lo) & (own_va[:, 0] < hi) & ~yva_prev
        if m.sum() < 100:
            continue
        sub = neigh_chg[m]
        q = np.quantile(sub, [0, .25, .5, .75, 1])
        for k in range(4):
            mm = m & (neigh_chg >= q[k]) & (neigh_chg <= q[k + 1])
            rows.append(dict(own_bin=f"[{lo},{hi})", neighbour_quartile=k + 1,
                             n=int(mm.sum()), onsets=int((yva_onset & mm).sum()),
                             onset_rate=float((yva_onset & mm).mean())))
    pd.DataFrame(rows).to_csv(OUT / "neighbour_lift_by_own_level.csv", index=False)

    # 2) Time-of-day and weekday onset rates (train and validation).
    t_va, z_va = np.divmod(va, panel.nz)
    hour = panel.time.hour.to_numpy()[t_va]
    dow = panel.time.dayofweek.to_numpy()[t_va]
    rows = []
    for h in range(24):
        m = hour == h
        rows.append(dict(split="val", group="hour", key=h, n=int(m.sum()),
                         onsets=int((yva_onset & m).sum()),
                         rate=float((yva_onset & m).mean())))
    for d in range(7):
        m = dow == d
        rows.append(dict(split="val", group="dow", key=d, n=int(m.sum()),
                         onsets=int((yva_onset & m).sum()),
                         rate=float((yva_onset & m).mean())))
    pd.DataFrame(rows).to_csv(OUT / "calendar_rates_val.csv", index=False)

    # 3) Incremental logistic models fitted on train, scored on validation.
    sets = {
        "own": (Xtr[0], Xva[0]),
        "own+cal": (np.hstack([Xtr[0], Xtr[1]]), np.hstack([Xva[0], Xva[1]])),
        "own+neigh": (np.hstack([Xtr[0], Xtr[2]]), np.hstack([Xva[0], Xva[2]])),
        "own+city": (np.hstack([Xtr[0], Xtr[3]]), np.hstack([Xva[0], Xva[3]])),
        "all": (np.hstack([Xtr[0], Xtr[1], Xtr[2], Xtr[3]]),
                np.hstack([Xva[0], Xva[1], Xva[2], Xva[3]])),
    }
    results = []
    for name, (a, b) in sets.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
        clf.fit(a, ytr_onset)
        score = clf.predict_proba(b)[:, 1]
        met = evaluate(panel, va, score)
        results.append(dict(model=name, **met))
        np.save(OUT / f"logit_val_{name.replace('+', '_')}.npy", score.astype(np.float32))
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in met.items()}, flush=True)
    pd.DataFrame(results).to_csv(OUT / "logistic_incremental_val.csv", index=False)


if __name__ == "__main__":
    main()

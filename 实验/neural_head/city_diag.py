"""Check whether city-hour systemic shock is predictable from previous-hour aggregates."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel

OUT = ROOT / "结果" / "neural_head" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    panel = Panel()
    r = panel.r
    state = panel.state
    onset = np.zeros_like(state)
    onset[1:] = state[1:] & ~state[:-1]
    city = r.mean(axis=1)
    high_frac = state.mean(axis=1)
    rows_rising = (r[1:] - r[:-1] >= .05).mean(axis=1)
    rows_rising = np.r_[0, rows_rising]
    hourly_onsets = onset.sum(axis=1)
    hour = panel.time.hour.to_numpy()
    dow = panel.time.dayofweek.to_numpy()
    feats = {
        "city_mean_lag1": np.r_[0, city[:-1]],
        "city_delta1": np.r_[0, city[1:] - city[:-1]][:-1].tolist()[:0] if False else None,
    }
    T = len(city)
    def lag(x, k):
        y = np.zeros_like(x); y[k:] = x[:-k]; return y
    feats = {
        "city_mean_lag1": lag(city, 1),
        "city_delta1": lag(city - lag(city, 1), 1),
        "city_delta3": lag(city - lag(city, 3), 1),
        "city_mean_minus_24": lag(city - lag(city, 24), 1),
        "city_highfrac_lag1": lag(high_frac, 1),
        "city_risingfrac_lag1": lag(rows_rising, 1),
        "city_onsets_lag1": lag(hourly_onsets.astype(float), 1),
        "city_onsets_lag24": lag(hourly_onsets.astype(float), 24),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "is_weekend": (dow >= 5).astype(float),
    }
    res = []
    for split, (a, b) in (("rolling", (panel.time.get_loc("2022-11-01 00:00"), panel.time.get_loc("2022-12-01 00:00"))),
                          ("val", (panel.time.get_loc("2022-12-01 00:00"), panel.time.get_loc("2023-01-01 00:00")))):
        y = hourly_onsets[a:b].astype(float)
        for name, x in feats.items():
            rho = spearmanr(x[a:b], y).statistic
            res.append(dict(split=split, feature=name, spearman=float(rho)))
        # predictability: linear fit on train period before a, evaluate correlation on split
        tr = slice(168, a)
        Xtr = np.column_stack([np.ones(a - 168)] + [x[tr] for x in feats.values()])
        Xva = np.column_stack([np.ones(b - a)] + [x[a:b] for x in feats.values()])
        coef = np.linalg.lstsq(Xtr, hourly_onsets[tr].astype(float), rcond=None)[0]
        pred = Xva @ coef
        res.append(dict(split=split, feature="linear_fit_pred", spearman=float(spearmanr(pred, y).statistic)))
        # concentration: share of onsets in top 25% hours
        k = int(len(y) * .25)
        res.append(dict(split=split, feature="top25pct_hour_share",
                        spearman=float(np.sort(y)[-k:].sum() / y.sum())))
    df = pd.DataFrame(res)
    df.to_csv(OUT / "city_hour_predictability.csv", index=False)
    print(df.pivot(index="feature", columns="split", values="spearman").round(3).to_string())


if __name__ == "__main__":
    main()

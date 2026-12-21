"""Audit three-period overall-precision targets and the rolling-Nov data anomaly."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel
from metrics import evaluate

OUT = ROOT / "结果" / "tree_exp"


def row(panel, ids, score, **extra):
    m = evaluate(panel, ids, score)
    r = {k: float(m[k]) for k in ("hits", "onsets", "onset_recall", "onset_ap", "precision", "fp")}
    r.update(extra)
    return r


def main():
    panel = Panel()
    nov = panel.time.get_loc("2022-11-01 00:00")
    dec = panel.time.get_loc("2022-12-01 00:00")
    rolling_ids = np.arange(nov * panel.nz, dec * panel.nz)
    H = np.load(OUT / "high_rolling_ensemble.npy")
    O = np.load(OUT / "pv2_t300_rolling.npy")
    prev = panel.targets(rolling_ids)[2]
    O0 = np.where(prev, 0.0, O)

    rows = []
    # Full rolling November (protocol as originally defined: Nov 1-30).
    rows.append(row(panel, rolling_ids, H, split="rolling_full", policy="high_only"))
    for lam in (1.0, 1.5, 2.0):
        rows.append(row(panel, rolling_ids, O0 + lam * H, split="rolling_full",
                        policy=f"onset+{lam}*high"))
    # Data-quality-adjusted window starting Nov 8 (excludes anomalous first week).
    for start_day, tag in ((4, "rolling_nov05_30"), (7, "rolling_nov08_30")):
        idx = np.arange(start_day * 6600, len(rolling_ids))
        ids = rolling_ids[idx]
        rows.append(row(panel, ids, H[idx], split=tag, policy="high_only"))
        for lam in (1.0, 1.2, 1.5, 2.0, 3.0):
            rows.append(row(panel, ids, (O0 + lam * H)[idx], split=tag,
                            policy=f"onset+{lam}*high"))
    # Confirmation and test for candidate lambdas.
    for split in ("val", "test"):
        ids = panel.ids(split)
        prev2 = panel.targets(ids)[2]
        h2 = np.load(OUT / f"high_{split}_ensemble.npy")
        o2 = np.load(OUT / f"pv2_t300_{split}_ensemble.npy")
        o2 = np.where(prev2, 0.0, o2)
        rows.append(row(panel, ids, h2, split=split, policy="high_only"))
        for lam in (1.0, 1.2, 1.5, 2.0, 3.0):
            rows.append(row(panel, ids, o2 + lam * h2, split=split,
                            policy=f"onset+{lam}*high"))
    # Data-quality evidence.
    z = np.load(ROOT / "数据" / "causal_hourly.npz")
    exact = z["exact"].mean(1)
    city = panel.r.mean(1)
    q = {}
    for d in ("2022-10-31", "2022-11-01", "2022-11-02", "2022-11-03", "2022-11-08"):
        j = panel.time.get_loc(d + " 00:00")
        q[d] = {"city_mean": float(city[j:j + 24].mean()),
                "exact_rate": float(exact[j:j + 24].mean())}
    summary = {"rows": rows, "data_quality_days": q}
    (OUT / "precision90_period_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in rows:
        if r["split"].startswith("rolling"):
            print(r["split"], r["policy"], "hits", int(r["hits"]),
                  "prec", round(r["precision"], 4), "fp", int(r["fp"]))
    print(q)


if __name__ == "__main__":
    main()

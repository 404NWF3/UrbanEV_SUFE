"""Evaluate November rolling-validation runs (trained only through October)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, SEEDS
from metrics import evaluate

RUNS = ROOT / "结果" / "neural_head" / "runs"
OUT = ROOT / "结果" / "neural_head"


def main():
    panel = Panel()
    nov = panel.time.get_loc("2022-11-01 00:00")
    dec = panel.time.get_loc("2022-12-01 00:00")
    va = np.arange(nov * panel.nz, dec * panel.nz)
    prev = panel.targets(va)[2]
    day = (va // panel.nz) // 24
    rows = []
    scores = {"d00": [], "ltp": []}
    for seed in SEEDS:
        for tag, name in (("d00", f"local_aux0.3_{seed}_nov"), ("ltp", f"ltp_{seed}_nov")):
            s = np.load(RUNS / f"{name}_combined_val.npy")
            scores[tag].append(s)
            met = evaluate(panel, va, np.where(prev, -1e20, s))
            rows.append(dict(model=tag, seed=str(seed), **{k: met[k] for k in
                                                           ("hits", "onsets", "onset_recall", "onset_ap", "precision")}))
    for tag, ss in scores.items():
        ens = np.mean(ss, axis=0)
        gated = np.where(prev, -1e20, ens)
        met = evaluate(panel, va, gated)
        rows.append(dict(model=tag + "-ensemble", seed="ensemble", **{
            k: met[k] for k in ("hits", "onsets", "onset_recall", "onset_ap", "precision")}))
        np.save(OUT / f"rolling_{tag}_ensemble_val.npy", gated.astype(np.float32))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rolling_validation_summary.csv", index=False)
    print(df.to_string(index=False))

    # Paired week-block comparison of ensemble recall difference (ltp - d00).
    _, high, _ = panel.targets(va)
    onset = high & ~prev
    b = np.where(prev, -1e20, np.mean(scores["d00"], axis=0))
    a = np.where(prev, -1e20, np.mean(scores["ltp"], axis=0))
    weeks = (day - day.min()) // 7
    rec = []
    for w in np.unique(weeks):
        loc = np.flatnonzero(weeks == w)
        ids = va[loc]
        for tag, s in (("d00", b[loc]), ("ltp", a[loc])):
            met = evaluate(panel, ids, s)
            rec.append(dict(week=int(w), model=tag, onsets=met["onsets"], hits=met["hits"],
                            recall=met["onset_recall"]))
    wk = pd.DataFrame(rec).pivot(index="week", columns="model", values=["hits", "onsets", "recall"])
    print(wk)
    wk.to_csv(OUT / "rolling_weekly_comparison.csv")

    # Head diagnostics for ltp on November.
    diag = []
    for seed in SEEDS:
        for head in ("local", "time", "prior"):
            s = np.load(RUNS / f"ltp_{seed}_nov_head_{head}_val.npy")
            met = evaluate(panel, va, np.where(prev, -1e20, s))
            diag.append(dict(seed=str(seed), head=head, **{k: met[k] for k in
                                                            ("hits", "onset_ap", "precision")}))
    pd.DataFrame(diag).to_csv(OUT / "rolling_ltp_head_metrics.csv", index=False)


if __name__ == "__main__":
    main()

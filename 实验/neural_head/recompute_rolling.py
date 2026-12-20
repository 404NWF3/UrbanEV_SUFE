"""Recompute November-only rolling-validation metrics after fixing the split boundary bug."""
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
    names = sorted({p.name.replace("_nov_combined_val.npy", "").rsplit("_", 1)[0]
                    for p in RUNS.glob("*_nov_combined_val.npy")})
    rows = []
    for tag in names:
        scores = []
        for seed in SEEDS:
            p = RUNS / f"{tag}_{seed}_nov_combined_val.npy"
            if not p.exists():
                continue
            s = np.load(p)[:len(va)]
            scores.append(s)
            m = evaluate(panel, va, np.where(prev, -1e20, s))
            rows.append(dict(model=tag, seed=str(seed), **{k: m[k] for k in
                                                           ("hits", "onset_ap", "precision", "recall")}))
        if len(scores) == len(SEEDS):
            ens = np.mean(scores, axis=0)
            m = evaluate(panel, va, np.where(prev, -1e20, ens))
            rows.append(dict(model=tag + "-ens", seed="ensemble", **{k: m[k] for k in
                                                                     ("hits", "onset_ap", "precision", "recall")}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rolling_nov_only_summary.csv", index=False)
    ens = df[df.seed == "ensemble"].sort_values("hits", ascending=False)
    onsets = int((panel.targets(va)[1] & ~prev).sum())
    print(f"November-only rolling validation (720 hours, onsets = {onsets})")
    print(ens.to_string(index=False))
    print("\nSingle seed rows for key models:")
    print(df[df.model.isin(["ltp_ao", "p2_ao", "p3_ao", "ltp"])].to_string(index=False))


if __name__ == "__main__":
    main()

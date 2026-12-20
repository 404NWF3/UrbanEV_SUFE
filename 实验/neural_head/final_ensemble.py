"""Locked neural-only ensemble: ltp_ao plus four published neural directions.

Equal-weight CDF-rank combination (0.5 vs 0.5), fixed before test scoring.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, SEEDS
from metrics import evaluate

RUNS = ROOT / "结果" / "neural_head" / "runs"
SCORES = ROOT / "结果" / "improve20" / "scores"
OUT = ROOT / "结果" / "neural_head"
OTHERS = ["D00-gate", "D04", "D07", "D13"]


def rank(x):
    return rankdata(x).astype(np.float32) / len(x)


def gated_ltp_ao(split):
    prefix = "combined_val" if split == "val" else "test"
    ss = [np.load(RUNS / f"ltp_ao_{s}_{prefix}.npy") for s in SEEDS]
    return np.mean(ss, axis=0)


def main():
    panel = Panel()
    rows = []
    for split in ("val", "test"):
        ids = panel.ids(split)
        prev = panel.targets(ids)[2]
        base = np.where(prev, -1e20, gated_ltp_ao(split))
        rb = rank(base)
        scores = []
        for m in OTHERS:
            s = np.load(SCORES / split / f"{m}_ensemble.npy")
            scores.append(rank(np.where(prev, -1e20, s)))
        blend = 0.5 * rb + 0.5 * np.mean(scores, axis=0)
        np.save(RUNS / f"neural_final_ensemble_{split}.npy", blend.astype(np.float32))
        for name, score in (("ltp_ao", base), ("ltp_ao+4dirs", blend)):
            met = evaluate(panel, ids, score)
            rows.append(dict(split=split, model=name, **{k: met[k] for k in
                ("hits", "onsets", "onset_recall", "onset_ap", "precision", "fp")}))
            print(split, name, {k: round(float(met[k]), 4) for k in
                                ("hits", "onset_recall", "onset_ap", "precision", "fp")})
    (OUT / "final_ensemble_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

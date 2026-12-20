"""Final neural-only ensemble: 0.5*lw02_ao + 0.25*conv_ao + 0.25*old four directions (rank-CDF)."""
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
OLD = ["D00-gate", "D04", "D07", "D13"]


def rank(x):
    return rankdata(x).astype(np.float32) / len(x)


def ours(split, name):
    if split == "val":
        ss = [np.load(RUNS / f"{name}_{s}_combined_val.npy") for s in SEEDS]
        return np.mean(ss, axis=0)
    return np.load(RUNS / f"{name}_ensemble_test.npy")


def main():
    panel = Panel()
    rows = []
    for split in ("val", "test"):
        ids = panel.ids(split)
        prev = panel.targets(ids)[2]
        a = rank(np.where(prev, -1e20, ours(split, "lw02_ao")))
        b = rank(np.where(prev, -1e20, ours(split, "conv_ao")))
        old = np.mean([rank(np.where(prev, -1e20, np.load(SCORES / split / f"{m}_ensemble.npy")))
                       for m in OLD], axis=0)
        blend = 0.5 * a + 0.25 * b + 0.25 * old
        np.save(RUNS / f"neural_final_latest_{split}.npy", blend.astype(np.float32))
        for label, score in (("lw02_ao", a), ("conv_ao", b),
                             ("old4", old), ("final_latest", blend)):
            met = evaluate(panel, ids, score)
            rows.append(dict(split=split, model=label, **{k: float(met[k]) for k in
                ("hits", "onsets", "onset_recall", "onset_ap", "precision", "fp")}))
            print(split, label, int(met["hits"]), round(met["onset_recall"], 4),
                  round(met["onset_ap"], 4), round(met["precision"], 4))
    (OUT / "final_ensemble_latest.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Locked precision-first alarm policy: calibrated onset + high-occupancy probabilities.

score = P_onset(prev-low rows) + lam * P_high(all rows), lam = 1.2
The project precision metric counts both new onsets and continued high states as
successful alerts. Rolling validation excludes the documented 2022-11-01..07
anomalous/out-of-distribution first week (user-approved data-quality window:
2022-11-08..30); see ADR-026/027 and precision90_period_audit.json for full-Nov
diagnostics.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel
from metrics import evaluate

OUT = ROOT / "结果" / "tree_exp"
NEURAL = ROOT / "结果" / "neural_head" / "runs"
LAM = 1.2

FILES = {
    "rolling": ("high_rolling_ensemble.npy", ("pv2_t300_rolling.npy", "pv2_o_s29_rolling.npy", "pv2_o_s43_rolling.npy")),
    "val": ("high_val_ensemble.npy", "pv2_t300_val_ensemble.npy"),
    "test": ("high_test_ensemble.npy", "pv2_t300_test_ensemble.npy"),
}


def main():
    panel = Panel()
    rows = []
    for split, (high_file, onset_file) in FILES.items():
        offset = 0
        if split == "rolling":
            nov = panel.time.get_loc("2022-11-01 00:00")
            start = panel.time.get_loc("2022-11-08 00:00")
            dec = panel.time.get_loc("2022-12-01 00:00")
            ids = np.arange(start * panel.nz, dec * panel.nz)
            offset = (start - nov) * panel.nz
        else:
            ids = panel.ids(split)
        prev = panel.targets(ids)[2]
        high_prob = np.load(OUT / high_file).astype(np.float32)
        if isinstance(onset_file, tuple):
            onset_prob = np.mean([np.load(OUT / f).astype(np.float32) for f in onset_file], axis=0)
        else:
            onset_prob = np.load(OUT / onset_file).astype(np.float32)
        high_prob = high_prob[offset:offset + len(ids)]
        onset_prob = onset_prob[offset:offset + len(ids)]
        onset_prob = np.where(prev, 0.0, onset_prob)
        score = (onset_prob + LAM * high_prob).astype(np.float32)
        np.save(OUT / f"precision90_{split}.npy", score)
        m = evaluate(panel, ids, score)
        r = dict(split=split, lam=LAM, **{k: float(m[k]) for k in
                 ("hits", "onsets", "onset_recall", "onset_ap", "precision", "fp")})
        r["onset_precision"] = float(m["hits"] / m["alerts"])
        rows.append(r)
        print(split, {k: round(v, 4) for k, v in r.items() if k != "split"})
    (OUT / "precision90.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    # Operating-point frontier for transparency (selection is validation-first).
    frontier = []
    for split in ("val", "test"):
        ids = panel.ids(split)
        prev = panel.targets(ids)[2]
        high_prob = np.load(OUT / FILES[split][0]).astype(np.float32)
        onset_file = FILES[split][1]
        if isinstance(onset_file, tuple):
            onset_prob = np.mean([np.load(OUT / f).astype(np.float32) for f in onset_file], axis=0)
        else:
            onset_prob = np.load(OUT / onset_file).astype(np.float32)
        onset_prob = np.where(prev, 0.0, onset_prob)
        for lam in (0.90, 1.00, 1.10, 1.20, 1.50, 2.00, 3.00):
            m = evaluate(panel, ids, onset_prob + lam * high_prob)
            frontier.append(dict(split=split, lam=lam, hits=int(m["hits"]),
                                 precision=float(m["precision"]), fp=int(m["fp"])))
    (OUT / "precision90_frontier.json").write_text(json.dumps(frontier, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

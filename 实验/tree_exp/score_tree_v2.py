"""Score pv2_t300 trees on test and evaluate tree+neural fusion on val/test."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, SEEDS
from metrics import evaluate
from tree_exp.features_ext import ExtFeatures

OUT = ROOT / "结果" / "tree_exp"
NEURAL = ROOT / "结果" / "neural_head" / "runs"
GROUPS = {"base", "price", "vol_dur2"}
MODELS = [("17", "pv2_t300_dec"), ("29", "pv2_t300_s29_dec"), ("43", "pv2_t300_s43_dec")]


def rank(x):
    return rankdata(x).astype(np.float32) / len(x)


def main():
    panel = Panel()
    ext = ExtFeatures(panel, published_price=True)
    tr_scores = {}
    val_scores = {}
    rows = []
    for tag, name in MODELS:
        val_scores[tag] = np.load(OUT / f"{name}.npy")
    ids = panel.ids("test")
    X, names = ext.build(ids, GROUPS)
    test_list = []
    for tag, name in MODELS:
        clf = joblib.load(OUT / f"{name}.joblib")
        s = clf.booster_.predict(X, num_threads=8).astype(np.float32)
        np.save(OUT / f"pv2_t300_test_{tag}.npy", s)
        test_list.append(s)
        m = evaluate(panel, ids, s)
        rows.append(dict(split="test", model=f"pv2_{tag}", **{k: float(m[k]) for k in
            ("hits", "onset_ap", "precision", "onset_recall")}))
    test_tree = np.mean(test_list, axis=0)
    np.save(OUT / "pv2_t300_test_ensemble.npy", test_tree.astype(np.float32))
    val_ids = panel.ids("val")
    val_tree = np.mean([val_scores[t] for t, _ in MODELS], axis=0)
    np.save(OUT / "pv2_t300_val_ensemble.npy", val_tree.astype(np.float32))
    m = evaluate(panel, ids, test_tree)
    rows.append(dict(split="test", model="pv2_tree_ens", **{k: float(m[k]) for k in
        ("hits", "onset_ap", "precision", "onset_recall")}))
    print("tree ens test", {k: round(float(m[k]), 4) for k in ("hits", "onset_ap", "precision", "onset_recall")})
    m = evaluate(panel, val_ids, val_tree)
    print("tree ens val ", {k: round(float(m[k]), 4) for k in ("hits", "onset_ap", "precision", "onset_recall")})

    def neural(split):
        if split == "val":
            return np.mean([np.load(NEURAL / f"lw02_ao_{s}_combined_val.npy") for s in SEEDS], axis=0)
        return np.load(NEURAL / "lw02_ao_ensemble_test.npy")

    for split, ids_s, tree_s in (("val", val_ids, val_tree), ("test", ids, test_tree)):
        prev = panel.targets(ids_s)[2]
        tr = np.where(prev, -1e20, tree_s)
        nr = np.where(prev, -1e20, neural(split))
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            m = evaluate(panel, ids_s, w * rank(tr) + (1 - w) * rank(nr))
            rows.append(dict(split=split, model=f"fusion_tree{w:.2f}_lw{1-w:.2f}", **{k: float(m[k]) for k in
                ("hits", "onset_ap", "precision", "onset_recall")}))
            print(split, f"tree{w:.2f}_lw{1-w:.2f}", int(m["hits"]), round(m["onset_ap"], 4),
                  round(m["precision"], 4))
    (OUT / "pv2_and_fusion.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

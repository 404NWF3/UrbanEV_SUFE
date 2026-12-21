"""Score extended tree models on test and evaluate tree + neural fusion on val/test."""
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
IMPROVE = ROOT / "结果" / "improve20" / "scores"
GROUPS = {"base", "price", "vol_dur"}


def rank(x):
    return rankdata(x).astype(np.float32) / len(x)


def main():
    panel = Panel()
    ext = ExtFeatures(panel, published_price=True)
    ids = panel.ids("test")
    X, names = ext.build(ids, GROUPS)
    prev = panel.targets(ids)[2]
    tree_scores = []
    rows = []
    for tag, name in (("17", "price_vol_dec"), ("29", "price_vol_s29_dec"), ("43", "price_vol_s43_dec")):
        clf = joblib.load(OUT / f"{name}.joblib")
        s = clf.booster_.predict(X, num_threads=8).astype(np.float32)
        np.save(OUT / f"price_vol_test_{tag}.npy", s)
        tree_scores.append(s)
        met = evaluate(panel, ids, s)
        rows.append(dict(split="test", model=f"pv_tree_{tag}", **{k: float(met[k]) for k in
            ("hits", "onset_ap", "precision", "onset_recall")}))
    tree_ens = np.mean(tree_scores, axis=0)
    np.save(OUT / "price_vol_test_ensemble.npy", tree_ens.astype(np.float32))
    met = evaluate(panel, ids, tree_ens)
    rows.append(dict(split="test", model="pv_tree_ens", **{k: float(met[k]) for k in
        ("hits", "onset_ap", "precision", "onset_recall")}))
    print("pv_tree_ens test", {k: round(float(met[k]), 4) for k in ("hits", "onset_ap", "precision", "onset_recall")})

    # Validation tree ensemble from saved dec-val scores and fusion with neural on val/test.
    val_tree = [np.load(OUT / f"{n}.npy") for n in ("price_vol_dec", "price_vol_s29_dec", "price_vol_s43_dec")]
    val_ids = panel.ids("val")
    val_prev = panel.targets(val_ids)[2]
    val_tree_ens = np.mean(val_tree, axis=0)
    met = evaluate(panel, val_ids, val_tree_ens)
    print("pv_tree_ens val ", {k: round(float(met[k]), 4) for k in ("hits", "onset_ap", "precision", "onset_recall")})

    # fusion weights grid chosen on val; report val and test for same weights
    def neural_scores(split):
        if split == "val":
            ss = [np.load(NEURAL / f"lw02_ao_{s}_combined_val.npy") for s in SEEDS]
            return np.mean(ss, axis=0)
        return np.load(NEURAL / "lw02_ao_ensemble_test.npy")

    for split, ids_s in (("val", val_ids), ("test", ids)):
        prev_s = panel.targets(ids_s)[2]
        tr = np.where(prev_s, -1e20, val_tree_ens if split == "val" else tree_ens)
        nr = np.where(prev_s, -1e20, neural_scores(split))
        rows_s = []
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            blend = w * rank(tr) + (1 - w) * rank(nr)
            m = evaluate(panel, ids_s, blend)
            rows_s.append(dict(split=split, model=f"fusion_tree{w:.2f}_neural{1-w:.2f}",
                               **{k: float(m[k]) for k in ("hits", "onset_ap", "precision", "onset_recall")}))
        print(split)
        for r in rows_s:
            print(" ", r["model"], int(r["hits"]), round(r["onset_ap"], 4), round(r["precision"], 4))
        rows.extend(rows_s)
    (OUT / "tree_test_and_fusion.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    rows2 = [dict(split="val", model="pv_tree_ens", **{k: float(evaluate(panel, val_ids, val_tree_ens)[k]) for k in
                                                       ("hits", "onset_ap", "precision", "onset_recall")})]
    (OUT / "val_tree_ens.json").write_text(json.dumps(rows2, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

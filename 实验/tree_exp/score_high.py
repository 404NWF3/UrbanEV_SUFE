"""Score high-target tree ensemble on test; evaluate gated tree and tree+neural fusion."""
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
MODELS = [("17", "high_dec17_dec"), ("29", "high_dec29_dec"), ("43", "high_dec43_dec")]


def rank(x):
    return rankdata(x).astype(np.float32) / len(x)


def gated(panel, ids, score):
    prev = panel.targets(ids)[2]
    return np.where(prev, -1e20, score.astype(np.float32))


def metrics_row(panel, ids, score):
    m = evaluate(panel, ids, score)
    return {k: float(m[k]) for k in ("hits", "onset_ap", "precision", "onset_recall")}


def main():
    panel = Panel()
    ext = ExtFeatures(panel, published_price=True)
    rows = []
    val_ids = panel.ids("val")
    val_list = [np.load(OUT / f"{name}.npy") for _, name in MODELS]
    val_tree = np.mean(val_list, axis=0).astype(np.float32)
    np.save(OUT / "high_val_ensemble.npy", val_tree)
    vg = gated(panel, val_ids, val_tree)
    rows.append(dict(split="val", model="high_tree_gated", **metrics_row(panel, val_ids, vg)))
    print("val high gated", rows[-1])
    # rank-average vs probability-average check on val
    vr = np.mean([rank(x) for x in val_list], axis=0)
    print("val rank gated", metrics_row(panel, val_ids, gated(panel, val_ids, vr)))

    ids = panel.ids("test")
    X, names = ext.build(ids, GROUPS)
    test_list = []
    for tag, name in MODELS:
        clf = joblib.load(OUT / f"{name}.joblib")
        s = clf.booster_.predict(X, num_threads=8).astype(np.float32)
        np.save(OUT / f"high_test_{tag}.npy", s)
        test_list.append(s)
        rows.append(dict(split="test", model=f"high_{tag}", **metrics_row(panel, ids, s)))
    test_tree = np.mean(test_list, axis=0).astype(np.float32)
    np.save(OUT / "high_test_ensemble.npy", test_tree)
    tg = gated(panel, ids, test_tree)
    rows.append(dict(split="test", model="high_tree_gated", **metrics_row(panel, ids, tg)))
    print("test high gated", rows[-1])

    # fusion with locked full neural ensemble, gated rank-CDF blend
    for split, ids_s, tscore, npath in (
        ("val", val_ids, val_tree, NEURAL / "neural_final_latest_val.npy"),
        ("test", ids, test_tree, NEURAL / "neural_final_latest_test.npy"),
    ):
        tg = gated(panel, ids_s, tscore)
        ng = gated(panel, ids_s, np.load(npath))
        for w in np.arange(0.0, 1.01, 0.05):
            s = w * rank(tg) + (1 - w) * rank(ng)
            r = dict(split=split, model=f"fusion_w{w:.2f}", **metrics_row(panel, ids_s, s))
            rows.append(r)
            print(split, f"w={w:.2f}", int(r["hits"]), round(r["onset_ap"], 4), round(r["precision"], 4))
    (OUT / "high_and_fusion.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    # rolling-Nov check of high tree + lw02 neural (available rolling predictions)
    nov = panel.time.get_loc("2022-11-01 00:00")
    dec = panel.time.get_loc("2022-12-01 00:00")
    rids = np.arange(nov * panel.nz, dec * panel.nz)
    rt = np.load(OUT / "pv2_high_rolling.npy")
    rlw = np.mean([np.load(NEURAL / f"lw02_ao_{s}_nov_combined_val.npy") for s in SEEDS], axis=0)
    rtg = gated(panel, rids, rt)
    rlg = gated(panel, rids, rlw)
    for w in (0.0, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0):
        s = w * rank(rtg) + (1 - w) * rank(rlg)
        r = dict(split="rolling_nov", model=f"fusion_lw02_w{w:.2f}", **metrics_row(panel, rids, s))
        rows.append(r)
        print("rolling", f"w={w:.2f}", int(r["hits"]), round(r["onset_ap"], 4), round(r["precision"], 4))
    (OUT / "high_and_fusion.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

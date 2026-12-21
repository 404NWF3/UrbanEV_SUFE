"""Train XGBoost hist tree on extended features for diversity ensemble."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, WINDOW
from metrics import evaluate
from tree_exp.features_ext import ExtFeatures

OUT = ROOT / "结果" / "tree_exp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("rolling", "dec"), default="rolling")
    ap.add_argument("--groups", default="base,price,vol_dur2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min_child_weight", type=float, default=5.0)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--colsample", type=float, default=1.0)
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--max_depth", type=int, default=0)
    ap.add_argument("--target", choices=("onset", "high"), default="high")
    ap.add_argument("--gating", action="store_true")
    ap.add_argument("--score_test", action="store_true")
    args = ap.parse_args()
    groups = set(g.strip() for g in args.groups.split(",") if g.strip())
    panel = Panel()
    t0 = time.monotonic()
    ext = ExtFeatures(panel)
    if args.split == "rolling":
        nov = panel.time.get_loc("2022-11-01 00:00")
        dec = panel.time.get_loc("2022-12-01 00:00")
        tr_ids = np.arange(WINDOW * panel.nz, nov * panel.nz)
        va_ids = np.arange(nov * panel.nz, dec * panel.nz)
    else:
        tr_ids, va_ids = panel.ids("train"), panel.ids("val")
    Xtr, names = ext.build(tr_ids, groups)
    Xva, names2 = ext.build(va_ids, groups)
    assert names == names2
    _, tr_high, tr_prev = panel.targets(tr_ids)
    ytr = ((tr_high & ~tr_prev) if args.target == "onset" else tr_high).astype(np.int32)
    print(f"built {Xtr.shape} in {time.monotonic()-t0:.1f}s", flush=True)
    clf = xgb.XGBClassifier(
        n_estimators=args.trees, learning_rate=args.lr, max_leaves=args.leaves,
        max_depth=args.max_depth, grow_policy="lossguide", tree_method="hist",
        min_child_weight=args.min_child_weight, reg_lambda=args.reg_lambda,
        colsample_bytree=args.colsample, subsample=args.subsample,
        random_state=args.seed, n_jobs=args.threads, eval_metric="logloss",
    )
    t1 = time.monotonic()
    clf.fit(Xtr, ytr)
    score = clf.predict_proba(Xva)[:, 1].astype(np.float32)
    out_prefix = OUT / f"{args.name}_{args.split}"
    np.save(out_prefix.with_suffix(".npy"), score)
    import joblib
    joblib.dump(clf, out_prefix.with_suffix(".joblib"))
    met = evaluate(panel, va_ids, score)
    print(args.name, "raw", {k: round(float(met[k]), 4) for k in
                             ("hits", "onset_ap", "precision", "onset_recall")}, flush=True)
    gmet = None
    if args.gating:
        prev = panel.targets(va_ids)[2]
        gmet = evaluate(panel, va_ids, np.where(prev, -1e20, score))
        print("gated", {k: round(float(gmet[k]), 4) for k in
                        ("hits", "onset_ap", "precision", "onset_recall")}, flush=True)
    meta = dict(name=args.name, split=args.split, groups=sorted(groups), n_features=len(names),
                seed=args.seed, trees=args.trees, leaves=args.leaves, lr=args.lr,
                min_child_weight=args.min_child_weight, reg_lambda=args.reg_lambda,
                fit_seconds=time.monotonic() - t1, metrics=met, gated=gmet)
    if args.score_test:
        test_ids = panel.ids("test")
        Xte, names3 = ext.build(test_ids, groups)
        assert names3 == names
        test_score = clf.predict_proba(Xte)[:, 1].astype(np.float32)
        np.save(OUT / f"{args.name}_test.npy", test_score)
        tmet = evaluate(panel, test_ids, test_score)
        tprev = panel.targets(test_ids)[2]
        tgmet = evaluate(panel, test_ids, np.where(tprev, -1e20, test_score))
        print("test raw", {k: round(float(tmet[k]), 4) for k in
                           ("hits", "onset_ap", "precision", "onset_recall")}, flush=True)
        print("test gated", {k: round(float(tgmet[k]), 4) for k in
                             ("hits", "onset_ap", "precision", "onset_recall")}, flush=True)
        meta["test_metrics"] = tmet
        meta["test_gated"] = tgmet
    out_prefix.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

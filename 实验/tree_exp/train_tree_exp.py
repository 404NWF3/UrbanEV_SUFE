"""Train and evaluate extended LightGBM onset tree on rolling/dec split."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, WINDOW
from metrics import evaluate
from tree_exp.features_ext import ExtFeatures

OUT = ROOT / "结果" / "tree_exp"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("rolling", "dec"), default="rolling")
    ap.add_argument("--groups", default="base",
                    help="comma list: base,price,vol_dur,vol_dur2,vol_dur3,v11,weather,network,poi")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--trees", type=int, default=160)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--lr", type=float, default=0.07)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min_child_samples", type=int, default=60)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--feature_fraction", type=float, default=1.0)
    ap.add_argument("--bagging_fraction", type=float, default=1.0)
    ap.add_argument("--max_depth", type=int, default=-1)
    ap.add_argument("--scale_pos_weight", type=float, default=1.0)
    ap.add_argument("--target", choices=("onset", "high"), default="onset")
    ap.add_argument("--objective", choices=("binary", "lambdarank", "rank_xendcg"), default="binary")
    ap.add_argument("--truncation", type=int, default=66)
    ap.add_argument("--extra_trees", action="store_true")
    ap.add_argument("--prev_weight", type=float, default=1.0,
                    help="sample weight for rows that were already high at t-1 (binary target)")
    ap.add_argument("--rows", choices=("all", "prev_high", "prev_normal"), default="all",
                    help="train only on previous state subset (binary target)")
    ap.add_argument("--recency_halflife", type=float, default=0.0,
                    help="exponential recency weight half-life in days (0 disables)")
    ap.add_argument("--gating", action="store_true", help="also report val metrics with prev-high gated")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "结果" / "refit")
    ap.add_argument("--published-price", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    groups = set(g.strip() for g in args.groups.split(",") if g.strip())
    panel = Panel()
    t0 = time.monotonic()
    ext = ExtFeatures(panel, published_price=args.published_price)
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
    tr_target, tr_high, tr_prev = panel.targets(tr_ids)
    ytr = ((tr_high & ~tr_prev) if args.target == "onset" else tr_high).astype(np.int32)
    print(f"built {Xtr.shape} with {len(names)} features in {time.monotonic()-t0:.1f}s", flush=True)
    params = dict(n_estimators=args.trees, learning_rate=args.lr,
                  num_leaves=args.leaves, min_child_samples=args.min_child_samples,
                  reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
                  colsample_bytree=args.feature_fraction,
                  subsample=args.bagging_fraction,
                  subsample_freq=1 if args.bagging_fraction < 1.0 else 0,
                  max_depth=args.max_depth, random_state=args.seed,
                  n_jobs=args.threads, verbosity=-1,
                  deterministic=True, force_col_wise=True, extra_trees=args.extra_trees)
    t1 = time.monotonic()
    if args.objective == "binary":
        params["scale_pos_weight"] = args.scale_pos_weight
        clf = lgb.LGBMClassifier(**params)
        row_mask = np.ones(len(ytr), dtype=bool)
        if args.rows == "prev_high":
            row_mask = tr_prev
        elif args.rows == "prev_normal":
            row_mask = ~tr_prev
        sw = None
        if args.prev_weight != 1.0:
            sw = np.where(tr_prev, args.prev_weight, 1.0).astype(np.float32)
        if args.recency_halflife > 0:
            tr_t = tr_ids // panel.nz
            age_days = (tr_t.max() - tr_t).astype(np.float64) / 24.0
            rw = (0.5 ** (age_days / args.recency_halflife)).astype(np.float32)
            sw = rw if sw is None else sw * rw
        clf.fit(Xtr[row_mask], ytr[row_mask], feature_name=names,
                sample_weight=None if sw is None else sw[row_mask])
    else:
        params["objective"] = args.objective
        params["lambdarank_truncation_level"] = args.truncation
        params.pop("scale_pos_weight", None)
        clf = lgb.LGBMRanker(**params)
        group_size = 24 * panel.nz
        assert len(ytr) % group_size == 0, "rank training rows must be full days"
        query_groups = np.full(len(ytr) // group_size, group_size, dtype=np.int32)
        clf.fit(Xtr, ytr, group=query_groups, feature_name=names)
    score = clf.booster_.predict(Xva, num_threads=args.threads).astype(np.float32)
    met = evaluate(panel, va_ids, score)
    if args.gating:
        prev = panel.targets(va_ids)[2]
        gmet = evaluate(panel, va_ids, np.where(prev, -1e20, score))
        print("gated", {k: round(float(gmet[k]), 4) for k in
                        ("hits", "onset_ap", "precision", "onset_recall")}, flush=True)
    out_prefix = args.output_dir / f"{args.name}_{args.split}"
    np.save(out_prefix.with_suffix(".npy"), score)
    import joblib
    model_path = out_prefix.with_suffix(".joblib")
    joblib.dump(clf, model_path)
    clf.booster_.save_model(str(out_prefix.with_suffix(".lgb")))
    imp = pd.DataFrame({"feature": names, "gain": clf.booster_.feature_importance("gain")}) \
        .sort_values("gain", ascending=False)
    imp.to_csv(out_prefix.with_suffix(".imp.csv"), index=False)
    meta = dict(published_price=args.published_price, target=args.target, name=args.name, split=args.split, groups=sorted(groups), n_features=len(names),
                n_train=len(tr_ids), n_val=len(va_ids), params=params,
                fit_seconds=time.monotonic() - t1,
                total_seconds=time.monotonic() - t0, metrics=met,
                top_features=imp.head(15)[["feature", "gain"]].to_dict("records"))
    out_prefix.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(args.name, args.split, {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                                  for k, v in met.items()}, flush=True)
    print(imp.head(12).to_string(index=False))


if __name__ == "__main__":
    main()

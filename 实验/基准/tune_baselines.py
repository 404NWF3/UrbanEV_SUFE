"""Validation-only hyperparameter search for the six classical baselines.

Stages
  reproduce : refit the ORIGINAL candidate grids and compare with 结果/基准/tab_validation.csv
  search    : stage-1 search on the fixed 65,536-row fit sample (seed 1248)
  stability : stage-2 re-check of top-K + original winner on 3 fit samples, then lock
  test      : score the LOCKED configs on the test split exactly once
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import FIT_SIZE, OUT, WORK, Panel
from metrics import evaluate
from tabular import ENDS, features

TUNE = OUT / "tuning"
CACHE = WORK / "tuning_cache"
for d in (TUNE, CACHE):
    d.mkdir(parents=True, exist_ok=True)

THREADS = 8
SEED = 17
FIT_SEEDS = (1248, 2027, 3031)          # 1248 = paper's fixed sample; others only for stability
MODELS = {                              # key: (paper label, feature group, family)
    "lrhist": ("Logistic L2 / 历史H", 1, "l2"),
    "lrl1":   ("Logistic L1 / 全特征", 4, "l1"),
    "lrl2":   ("Logistic L2 / 全特征", 4, "l2"),
    "rf":     ("随机森林 / 全特征", 4, "rf"),
    "gb1":    ("LightGBM / 历史H", 1, "gb"),
    "gb2":    ("LightGBM / H+日历", 2, "gb"),
    "gb3":    ("LightGBM / +区域属性", 3, "gb"),
    "gb4":    ("LightGBM / 全特征", 4, "gb"),
}
DEFAULT_MODELS = ["lrhist", "lrl1", "lrl2", "rf", "gb1", "gb2", "gb3", "gb4"]   # user-confirmed scope

# Exactly the candidates of 实验/tabular.py::configs()/build()
ORIGINAL = {
    "lrhist": [{"C": c} for c in (.01, .1, 1.)],
    "lrl1":   [{"C": c} for c in (.01, .1, 1.)],
    "lrl2":   [{"C": c} for c in (.01, .1, 1.)],
    "rf":     [{"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 20, "max_features": "sqrt"},
               {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 6, "max_features": "sqrt"}],
    **{f"gb{g}": [{"n_estimators": 160, "learning_rate": .07, "num_leaves": l,
                   "min_child_samples": 60, "reg_lambda": 1.} for l in (15, 31)] for g in (1, 2, 3, 4)},
}


# ---------------------------------------------------------------- search spaces
def search_space(family, n_iter):
    if family in ("l1", "l2"):
        # Full grid (cheap): 13 C values x 2 class weights = 26 configs
        return [{"C": float(c), "class_weight": cw}
                for c in np.logspace(-4, 2, 13) for cw in (None, "balanced")]
    if family == "rf":
        space = {"n_estimators": [200, 400],
                 "max_depth": [6, 8, 10, 14, 18, 24, None],
                 "min_samples_leaf": [1, 3, 6, 10, 20, 50, 100],
                 "max_features": ["sqrt", 0.3, 0.5, 0.8],
                 "class_weight": [None, "balanced_subsample"],
                 "max_samples": [None, 0.5]}
        return [dict(p) for p in ParameterSampler(space, n_iter=n_iter, random_state=2026)]
    space = {"num_leaves": [7, 15, 31, 63, 127],
             "learning_rate": [0.02, 0.05, 0.1],
             "min_child_samples": [20, 60, 120, 240, 480],
             "subsample": [0.7, 0.85, 1.0],
             "colsample_bytree": [0.6, 0.8, 1.0],
             "reg_lambda": [0., 1., 5., 20.],
             "reg_alpha": [0., 0.1, 1.],
             "scale_pos_weight": [1., 3., 10.],
             "max_bin": [63, 255]}
    out = [dict(p) for p in ParameterSampler(space, n_iter=n_iter, random_state=2026)]
    for p in out:
        p["n_estimators"] = 3000      # upper bound, early stopping on validation logloss
        p["early_stopping"] = 100
    return out


# ---------------------------------------------------------------- model building
def build(family, p):
    if family in ("l1", "l2"):
        lr = LogisticRegression(penalty=family, C=p["C"], class_weight=p.get("class_weight"),
                                solver="liblinear" if family == "l1" else "lbfgs",
                                max_iter=p.get("max_iter", 1000), tol=1e-4, random_state=SEED)
        return make_pipeline(StandardScaler(), lr)
    if family == "rf":
        return RandomForestClassifier(criterion="gini", random_state=SEED, n_jobs=THREADS,
                                      class_weight=p.get("class_weight"),
                                      max_samples=p.get("max_samples"),
                                      **{k: p[k] for k in ("n_estimators", "max_depth",
                                                           "min_samples_leaf", "max_features")})
    kw = {k: v for k, v in p.items() if k not in ("early_stopping",)}
    if kw.get("subsample", 1.0) < 1.0:
        kw["subsample_freq"] = 1      # LightGBM ignores subsample unless freq > 0
    return lgb.LGBMClassifier(random_state=SEED, n_jobs=THREADS, verbosity=-1,
                              deterministic=True, force_col_wise=True, **kw)


def fit_predict(family, p, x, y, vx, vy):
    """Return (validation score, fitted model, extra info)."""
    model = build(family, p)
    info = {"converged": True, "best_iter": np.nan}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if family == "gb" and p.get("early_stopping"):
            model.fit(x, y, eval_set=[(vx, vy)], eval_metric="binary_logloss",
                      callbacks=[lgb.early_stopping(p["early_stopping"], first_metric_only=True,
                                                    verbose=False)])
            info["best_iter"] = int(model.best_iteration_ or p["n_estimators"])
        else:
            model.fit(x, y)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            info["converged"] = False
    return proba(model, vx, info["best_iter"]), model, info


def proba(model, x, best_iter=np.nan):
    if isinstance(model, lgb.LGBMClassifier):
        it = None if (best_iter is None or np.isnan(best_iter)) else int(best_iter)
        return model.booster_.predict(x, num_iteration=it, num_threads=THREADS).astype(np.float32)
    return model.predict_proba(x)[:, 1].astype(np.float32)


# ---------------------------------------------------------------- data cache
def matrices(panel, fit_seed):
    f = CACHE / f"feat_fit{fit_seed}.npz"
    if not f.exists():
        tr = panel.sample("train", FIT_SIZE, fit_seed)
        va = panel.ids("val")
        np.savez(f, x=features(panel, tr), y=panel.targets(tr)[1],
                 vx=features(panel, va), vy=panel.targets(va)[1])
    d = np.load(f)
    return d["x"], d["y"], d["vx"], d["vy"]


def rank_key(row, rule):
    return (row["hits"], row["onset_ap"]) if rule == "hits" else (row["onset_ap"], row["hits"])


def run_one(panel, key, p, fit_seed, tag):
    _, group, family = MODELS[key]
    end = ENDS[group - 1]
    x, y, vx, vy = matrices(panel, fit_seed)
    t0 = time.time()
    score, model, info = fit_predict(family, p, x[:, :end], y, vx[:, :end], vy)
    stats = evaluate(panel, panel.ids("val"), score)
    nonzero = (int(np.count_nonzero(model[-1].coef_)) if family in ("l1", "l2") else np.nan)
    return dict(model=key, tag=tag, fit_seed=fit_seed, family=family, features=end,
                params=json.dumps(p, ensure_ascii=False, sort_keys=True), nonzero=nonzero,
                seconds=round(time.time() - t0, 1), **info, **stats)


# ---------------------------------------------------------------- stages
def stage_reproduce(panel, keys):
    ref = pd.read_csv(OUT / "tab_validation.csv")
    rows = []
    for key in keys:
        for p in ORIGINAL[key]:
            r = run_one(panel, key, p, 1248, "original")
            fam = MODELS[key][2]
            pv = {"l1": p.get("C"), "l2": p.get("C"), "rf": p.get("max_depth"),
                  "gb": p.get("num_leaves")}[fam]
            hit = ref[(ref.model == key) & np.isclose(ref.param.astype(float), float(pv))]
            r["ref_hits"] = int(hit.hits.iloc[0]) if len(hit) else np.nan
            r["ref_onset_ap"] = float(hit.onset_ap.iloc[0]) if len(hit) else np.nan
            r["match"] = bool(len(hit) and r["hits"] == r["ref_hits"]
                              and abs(r["onset_ap"] - r["ref_onset_ap"]) < 2e-3)
            rows.append(r)
            print(key, pv, "hits", r["hits"], "ref", r["ref_hits"],
                  "onset_ap %.4f ref %.4f" % (r["onset_ap"], r["ref_onset_ap"]), "OK" if r["match"] else "DIFF",
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TUNE / "reproduce.csv", index=False)
    print("\nMATCH RATE:", df.match.mean())


def boundary_space(family):
    """One-step outward probes for parameters that landed on stage-1 search boundaries."""
    if family == "rf":
        base = {"class_weight": "balanced_subsample", "max_depth": 18, "max_features": 0.8,
                "max_samples": None, "min_samples_leaf": 1, "n_estimators": 400}
        return [{**base, "max_features": 1.0},
                {**base, "n_estimators": 600},
                {**base, "n_estimators": 600, "max_features": 1.0}]
    if family == "gb":
        base = {"colsample_bytree": 1.0, "early_stopping": 100, "learning_rate": 0.05,
                "max_bin": 63, "min_child_samples": 240, "n_estimators": 3000,
                "num_leaves": 7, "reg_alpha": 1.0, "reg_lambda": 20.0,
                "scale_pos_weight": 10.0, "subsample": 0.7}
        return [
            {**base, "num_leaves": 4},
            {**base, "reg_alpha": 5.0},
            {**base, "reg_lambda": 50.0},
            {**base, "scale_pos_weight": 20.0},
            {**base, "scale_pos_weight": 30.0},
            {**base, "subsample": 0.5},
            {**base, "max_bin": 31},
            {**base, "num_leaves": 4, "reg_lambda": 50.0, "scale_pos_weight": 20.0},
        ]
    return []


def stage_boundary(panel, keys, rule):
    path = TUNE / "search_validation.csv"
    done = pd.read_csv(path)
    for key in keys:
        family = MODELS[key][2]
        candidates = boundary_space(family)
        for i, p in enumerate(candidates):
            pj = json.dumps(p, ensure_ascii=False, sort_keys=True)
            if ((done.model == key) & (done.params == pj) & (done.fit_seed == 1248)).any():
                continue
            r = run_one(panel, key, p, 1248, "search")
            done = pd.concat([done, pd.DataFrame([r])], ignore_index=True)
            done.to_csv(path, index=False)
            print(f"[boundary {key} {i+1}/{len(candidates)}] hits={r['hits']} "
                  f"onset_ap={r['onset_ap']:.4f} ap={r['ap']:.4f} iter={r['best_iter']} {r['seconds']}s",
                  flush=True)
    summarize(done, rule)


def stage_search(panel, keys, n_iter, rule):
    path = TUNE / "search_validation.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    for key in keys:
        family = MODELS[key][2]
        candidates = [("original", p) for p in ORIGINAL[key]] + \
                     [("search", p) for p in search_space(family, n_iter)]
        for i, (tag, p) in enumerate(candidates):
            pj = json.dumps(p, ensure_ascii=False, sort_keys=True)
            if len(done) and ((done.model == key) & (done.params == pj) & (done.fit_seed == 1248)).any():
                continue                                          # resumable
            r = run_one(panel, key, p, 1248, tag)
            done = pd.concat([done, pd.DataFrame([r])], ignore_index=True)
            done.to_csv(path, index=False)                        # checkpoint after every fit
            print(f"[{key} {i+1}/{len(candidates)}] hits={r['hits']} onset_ap={r['onset_ap']:.4f} "
                  f"ap={r['ap']:.4f} {r['seconds']}s", flush=True)
    summarize(done, rule)


def summarize(df, rule):
    lines = []
    for key, g in df[df.fit_seed == 1248].groupby("model", sort=False):
        g = g.assign(_k=g.apply(lambda r: rank_key(r, rule), axis=1)).sort_values("_k", ascending=False)
        lines.append(f"## {key}\n")
        lines.append(g.head(10)[["tag", "hits", "onset_ap", "ap", "precision", "converged",
                                 "best_iter", "params"]].to_markdown(index=False))
        lines.append("")
    (TUNE / "search_top10.md").write_text("\n".join(lines), encoding="utf-8")


def stage_stability(panel, keys, top_k, rule):
    df = pd.read_csv(TUNE / "search_validation.csv")
    stab_path = TUNE / "stability_validation.csv"
    stab = pd.read_csv(stab_path) if stab_path.exists() else pd.DataFrame()
    locked = {}
    for key in keys:
        g = df[(df.model == key) & (df.fit_seed == 1248)].copy()
        g["_k"] = g.apply(lambda r: rank_key(r, rule), axis=1)
        orig = g[g.tag == "original"].sort_values("_k", ascending=False).head(1)   # paper's winner
        top = g[g.tag == "search"].sort_values("_k", ascending=False).head(top_k)
        pool = pd.concat([orig, top]).drop_duplicates("params")
        for pj in pool.params:
            p = json.loads(pj)
            for s in FIT_SEEDS:
                if len(stab) and ((stab.model == key) & (stab.params == pj) & (stab.fit_seed == s)).any():
                    continue
                base = g[g.params == pj]
                r = (base.iloc[0].to_dict() if s == 1248 else run_one(panel, key, p, s, "stability"))
                stab = pd.concat([stab, pd.DataFrame([r])], ignore_index=True)
                stab.to_csv(stab_path, index=False)
        sg = stab[(stab.model == key) & stab.params.isin(pool.params)]
        agg = sg.groupby("params").agg(hits_mean=("hits", "mean"), hits_min=("hits", "min"),
                                       onset_ap_mean=("onset_ap", "mean"),
                                       onset_ap_std=("onset_ap", "std"), n=("hits", "size")).reset_index()
        agg = agg[agg.n == len(FIT_SEEDS)]
        agg["is_original"] = agg.params.isin(orig.params)
        sort_cols = ["hits_mean", "onset_ap_mean"] if rule == "hits" else ["onset_ap_mean", "hits_mean"]
        agg = agg.sort_values(sort_cols, ascending=False)
        agg.to_csv(TUNE / f"stability_{key}.csv", index=False)
        best = agg.iloc[0]
        locked[key] = {"params": json.loads(best.params), "is_original": bool(best.is_original),
                       "val_hits_mean": float(best.hits_mean),
                       "val_onset_ap_mean": float(best.onset_ap_mean), "rule": rule}
        print(key, "LOCKED", best.params, "orig" if best.is_original else "new", flush=True)
    text = json.dumps(locked, ensure_ascii=False, indent=2, sort_keys=True)
    (TUNE / "locked.json").write_text(text, encoding="utf-8")
    (TUNE / "locked.sha256").write_text(hashlib.sha256(text.encode()).hexdigest(), encoding="utf-8")


def stage_test(panel, keys, force):
    lj = TUNE / "locked.json"
    if not lj.exists():
        raise SystemExit("locked.json missing: run `stability` first.")
    text = lj.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != (TUNE / "locked.sha256").read_text().strip():
        raise SystemExit("locked.json was edited after locking. Refusing to score test.")
    out = TUNE / "test_metrics_tuned.csv"
    if out.exists() and not force:
        raise SystemExit("Test already scored once. Use --force only if the user explicitly asks.")
    locked = json.loads(text)
    tr, te = panel.fit_ids(), panel.ids("test")                   # paper's 65,536 rows (seed 1248)
    x, y, vx, vy = matrices(panel, 1248)
    tx = features(panel, te)
    paper = pd.read_csv(OUT / "test_metrics.csv").set_index("model")
    rows = []
    for key in keys:
        _, group, family = MODELS[key]
        end, p = ENDS[group - 1], locked[key]["params"]
        _, model, info = fit_predict(family, p, x[:, :end], y, vx[:, :end], vy)   # same val-based early stop
        score = proba(model, tx[:, :end], info["best_iter"])
        np.savez(CACHE / f"tuned_{key}-test.npz", score=score)
        joblib.dump(model, CACHE / f"tuned_{key}.joblib", compress=1)
        r = dict(model=key, version="tuned", params=json.dumps(p, ensure_ascii=False),
                 **evaluate(panel, te, score))
        rows.append(r)
        if key in paper.index:
            rows.append(dict(model=key, version="paper", params="", **paper.loc[key].dropna().to_dict()))
        print(key, "tuned hits", r["hits"], "paper hits", paper.loc[key, "hits"] if key in paper.index else "-",
              flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["reproduce", "search", "boundary", "stability", "test"])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    ap.add_argument("--n-iter", type=int, default=60, help="random-search size for rf / gb")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--rule", choices=["hits", "onset_ap"], default="hits",
                    help="hits = paper rule (hits, onset_ap); onset_ap = (onset_ap, hits)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    panel = Panel()
    with threadpool_limits(limits=THREADS):
        if a.stage == "reproduce":
            stage_reproduce(panel, a.models)
        elif a.stage == "search":
            stage_search(panel, a.models, a.n_iter, a.rule)
        elif a.stage == "boundary":
            stage_boundary(panel, a.models, a.rule)
        elif a.stage == "stability":
            stage_stability(panel, a.models, a.top_k, a.rule)
        else:
            stage_test(panel, a.models, a.force)

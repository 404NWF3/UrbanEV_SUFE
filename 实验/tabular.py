"""Identical training rows across course models and neural baselines; one extra full-data GBDT."""
import argparse

from data import OUT, WORK, Panel, save_predictions
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from metrics import evaluate

HISTORY = ["current","lag1","lag2","lag3","lag6","lag12","day","two_days","week",
           "diff1","diff3"] + [f"{op}{k}" for k in (3,24,168) for op in ("mean","std","max")]
CALENDAR = ["hour_sin","hour_cos","dow_sin","dow_cos","weekend"]
STATIC = ["log_capacity","log_stations"]
CITY = ["city_mean","city_change","city_daymean"]
NAMES = HISTORY + CALENDAR + STATIC + CITY
ENDS = np.cumsum([len(HISTORY), len(CALENDAR), len(STATIC), len(CITY)])


def features(panel, ids):
    a = np.empty((len(ids), len(NAMES)), dtype=np.float32)
    city = panel.r.mean(axis=1)
    city_day = pd.Series(city).rolling(24).mean().to_numpy()
    hour, dow = panel.time.hour.to_numpy(), panel.time.dayofweek.to_numpy()
    for first in range(0, len(ids), 8192):
        sel = ids[first:first+8192]
        j, z = np.divmod(sel, panel.nz)
        w = panel.windows(sel)
        columns = [w[:,-i] for i in (1,2,3,4,7,13,24,48,168)]
        columns += [w[:,-1]-w[:,-2], w[:,-1]-w[:,-4]]
        for k in (3, 24, 168):
            v = w[:,-k:]
            columns.extend((v.mean(1), v.std(1), v.max(1)))
        columns.extend((np.sin(2*np.pi*hour[j]/24), np.cos(2*np.pi*hour[j]/24),
                        np.sin(2*np.pi*dow[j]/7), np.cos(2*np.pi*dow[j]/7), dow[j]>=5,
                        np.log1p(panel.capacity[z]), np.log1p(panel.stations[z]),
                        city[j-1], city[j-1]-city[j-2], city_day[j-1]))
        a[first:first+len(sel)] = np.column_stack(columns)
    return a


def configs():
    yield "lrweak", 4, [("l2", 100000.)]
    yield "lrl1", 4, [("l1", c) for c in (.01,.1,1.)]
    yield "lrl2", 4, [("l2", c) for c in (.01,.1,1.)]
    yield "lrhist", 1, [("l2", c) for c in (.01,.1,1.)]
    yield "rf", 4, [("rf", p) for p in (8,14)]
    for g in (1,2,3,4):
        yield f"gb{g}", g, [("gb", l) for l in (15,31)]
    yield "gbfull", 4, [("gb", l) for l in (15,31)]


def build(family, value):
    if family in ("l1", "l2"):
        model = LogisticRegression(penalty=family, C=value,
                                   solver="liblinear" if family == "l1" else "lbfgs",
                                   max_iter=1000, tol=.0001, random_state=17)
        return make_pipeline(StandardScaler(), model)
    if family == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=value,
                                      min_samples_leaf=20 if value==8 else 6, max_features="sqrt",
                                      random_state=17, n_jobs=3)
    return lgb.LGBMClassifier(n_estimators=160, learning_rate=.07, num_leaves=value,
                              min_child_samples=60, reg_lambda=1., random_state=17,
                              n_jobs=3, verbosity=-1, deterministic=True, force_col_wise=True)


def probability(model, x):
    # The native LightGBM predictor accepts the same numeric matrix used in fit.
    if isinstance(model, lgb.LGBMClassifier):
        return model.booster_.predict(x, num_threads=3)
    return model.predict_proba(x)[:,1]


def fit(panel):
    tr, va = panel.fit_ids(), panel.ids("val")
    x, y = features(panel, tr), panel.targets(tr)[1]
    vx = features(panel, va)
    rows, winners = [], []
    for name, group, candidates in configs():
        if name == "gbfull":
            ii = panel.ids("train")
            x, y = features(panel, ii), panel.targets(ii)[1]
        end = ENDS[group-1]
        best = None
        for family, value in candidates:
            model = build(family, value)
            model.fit(x[:,:end], y)
            score = probability(model, vx[:,:end]).astype(np.float32)
            stats = evaluate(panel, va, score)
            coeff = (np.count_nonzero(model[-1].coef_) if family in ("l1","l2") else np.nan)
            row = dict(model=name, group=group, family=family, param=value, features=end,
                       train_n=len(y), nonzero=coeff, **stats)
            rows.append(row)
            ranking = (row["hits"], row["onset_ap"])
            if best is None or ranking > best:
                best, selected = ranking, row
                joblib.dump(model, WORK / f"{name}.joblib", compress=1)
        winners.append(selected)
        print(name, selected["param"], selected["hits"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "tab_validation.csv", index=False)
    pd.DataFrame(winners).to_csv(OUT / "tab_locked.csv", index=False)


def score_test(panel):
    ids = panel.ids("test")
    x = features(panel, ids)
    for name, group, _ in configs():
        model = joblib.load(WORK / f"{name}.joblib")
        score = probability(model, x[:,:ENDS[group-1]])
        save_predictions(name, "test", score)
    j, z = np.divmod(ids, panel.nz)
    for name, lag in (("persist",1),("day",24),("week",168)):
        score = panel.r[j-lag,z]
        save_predictions(name, "test", score, score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "test"])
    stage = parser.parse_args().stage
    p = Panel()
    with threadpool_limits(limits=3):
        (fit if stage=="fit" else score_test)(p)


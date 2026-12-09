"""Original full-data LightGBM, its onset-label control, and a forward-only teacher."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import OUT, Panel
from metrics import evaluate
from tabular import NAMES, build, features, probability

DEST = Path(os.environ.get("URBANEV_TREE_OUTPUT", OUT / "improve20" / "trees"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def fit(panel):
    tr = panel.ids("train")
    x = features(panel, tr)
    _, high, prev = panel.targets(tr)
    onset = high & ~prev
    folds = np.array_split(np.arange(*panel.bounds["train"]), 4)
    teacher = np.full(panel.r.size, np.nan, dtype=np.float32)
    fold_log = []
    for index in range(1, len(folds)):
        hours = folds[index]
        start, stop = (hours[0] - folds[0][0]) * panel.nz, (hours[-1] + 1 - folds[0][0]) * panel.nz
        model = build("gb", 31)
        model.fit(x[:start], onset[:start])
        teacher[tr[start:stop]] = probability(model, x[start:stop]).astype(np.float32)
        fold_log.append(dict(train_last=str(panel.time[hours[0]-1]), first_target=str(panel.time[hours[0]]),
                             last_target=str(panel.time[hours[-1]]), train_n=int(start), target_n=int(stop-start)))
        print("Completed teacher fold", index, fold_log[-1], flush=True)
    train_oof = tr[len(folds[0]) * panel.nz:]
    assert np.array_equal(np.flatnonzero(np.isfinite(teacher)), train_oof)
    teacher_path = DEST / "teacher_onset_oof.npy"
    tmp = teacher_path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, teacher)
    tmp.replace(teacher_path)
    val_ids = panel.ids("val")
    vx = features(panel, val_ids)
    val_pred = {}
    metrics, model_digests = {}, {}
    for target, label in (("high", high), ("onset", onset)):
        model = build("gb", 31)
        model.fit(x, label)
        path = DEST / f"{target}.lgb"
        tmp = path.with_suffix(".tmp")
        model.booster_.save_model(str(tmp))
        tmp.replace(path)
        model_digests[target] = digest(path)
        val_pred[target] = probability(model, vx).astype(np.float32)
        metrics[target] = evaluate(panel, val_ids, val_pred[target])
        print("Full model", target, metrics[target], flush=True)
    write_npz(DEST / "val.npz", **val_pred)
    note = dict(lightgbm=lgb.__version__, platform=platform.system(), machine=platform.machine(), slurm_id=os.environ.get("SLURM_JOB_ID"),
                training_n=len(tr), training_positive_high=int(high.sum()), training_positive_onset=int(onset.sum()),
                features=NAMES, params=model.get_params(), teacher_folds=fold_log,
                oof_n=len(train_oof), oof_sha256=digest(teacher_path), models_sha256=model_digests,
                val_sha256=digest(DEST / "val.npz"), validation=metrics)
    tmp = DEST / "fit_info.tmp"
    tmp.write_text(json.dumps(note, indent=2, allow_nan=False)+"\n")
    tmp.replace(DEST / "fit_info.json")


def check_validation_lock():
    lock = json.loads((OUT/"improve20"/"selection.json").read_text())
    for name in ("val.npz", "enriched_val.npy"):
        if digest(DEST/name) != lock["tree_validation_hashes"][name]:
            raise ValueError(f"Tree validation input differs from frozen selection: {name}")


def score_test(panel):
    meta = json.loads((DEST / "fit_info.json").read_text())
    ids = panel.ids("test")
    x = features(panel, ids)
    preds = {}
    for target in ("high", "onset"):
        path = DEST / f"{target}.lgb"
        assert digest(path) == meta["models_sha256"][target]
        booster = lgb.Booster(model_file=str(path))
        preds[target] = booster.predict(x, num_threads=3).astype(np.float32)
    write_npz(DEST / "test.npz", **preds)


def enriched_features(panel, ids, priors):
    t, z = np.divmod(ids, panel.nz)
    hour = panel.time.hour.to_numpy()[t]
    dow = panel.time.dayofweek.to_numpy()[t]
    columns = [features(panel, ids), z, hour, dow, priors[t, z]]
    names = [*NAMES, "region_category", "hour_integer", "dow_integer",
             "zone_risk", "zone_hour_risk", "zone_weekhour_risk", "recent_onsets", "since_last_onset"]
    for d in range(1, 7):
        lag = t - d*24
        columns.extend((panel.r[lag, z], panel.state[lag, z] & ~panel.state[lag-1, z]))
        names.extend((f"rate_lag{d}d", f"onset_lag{d}d"))
    return np.column_stack(columns).astype(np.float32, copy=False), names


def write_npy(path, arr):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, arr)
    tmp.replace(path)


def enriched(panel, stage):
    from improve20.extensions import prior_features
    priors = prior_features(panel)
    path = DEST / "enriched.lgb"
    if stage == "enriched-fit":
        tr = panel.ids("train")
        train_x, names = enriched_features(panel, tr, priors)
        _, high, prev = panel.targets(tr)
        clf = build("gb", 31)
        clf.fit(train_x, high & ~prev, feature_name=names,
                categorical_feature=[names.index("region_category")])
        tmp = path.with_suffix(".tmp")
        clf.booster_.save_model(str(tmp))
        tmp.replace(path)
        va = panel.ids("val")
        val_x, _ = enriched_features(panel, va, priors)
        score = probability(clf, val_x).astype(np.float32)
        write_npy(DEST / "enriched_val.npy", score)
        meta = dict(platform=platform.system(), machine=platform.machine(), features=names, categorical=["region_category"], n_train=len(tr),
                    params=clf.get_params(), model_sha256=digest(path),
                    val_sha256=digest(DEST / "enriched_val.npy"),
                    slurm_id=os.environ.get("SLURM_JOB_ID"), lightgbm=lgb.__version__,
                    validation=evaluate(panel, va, score))
        tmp = DEST / "enriched_info.tmp"
        tmp.write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
        tmp.replace(DEST / "enriched_info.json")
        print(meta["validation"], flush=True)
    else:
        meta = json.loads((DEST / "enriched_info.json").read_text())
        assert digest(path) == meta["model_sha256"]
        ids = panel.ids("test")
        test_x, names = enriched_features(panel, ids, priors)
        assert names == meta["features"]
        score = lgb.Booster(model_file=str(path)).predict(test_x, num_threads=3)
        write_npy(DEST / "enriched_test.npy", score.astype(np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","test","enriched-fit","enriched-test"))
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.stage in ("test", "enriched-test"):
        check_validation_lock()
    with threadpool_limits(limits=3):
        panel = Panel()
        if args.stage.startswith("enriched-"):
            enriched(panel,args.stage)
        else:
            (fit if args.stage=="fit" else score_test)(panel)

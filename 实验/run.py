"""Replay the time-safe tree/sequence model and the neural control from weights."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import RESULTS, SEEDS, Panel
from metrics import alarm_list
from neural_head.heads import MultiView
from neural_head.train_head import BatchSource, predict
from run_adr019 import score_checkpoints
from tree_exp.final_fusion import contributions, percentile

FOLDER = RESULTS / "ADR024"
SPLITS = ("val", "test")
GROUPS = {
    "high": {"base", "vol_dur2", "price"},
    "onset": {"base", "vol_dur2", "price"},
    "base": {"base"},
    "load": {"base", "vol_dur2"},
}


def neural(panel, folder, fit="dec", published=False):
    src = BatchSource(
        panel, "cpu", prior_version="v2", use_ext=True, ext_fit=fit, published_price=published
    )
    assert src.prior_dim == 44
    model = MultiView(use_neigh=False, aux_onset=True, prior_dim=src.prior_dim)
    runs = {s: [] for s in SPLITS}
    for seed in SEEDS:
        path = folder / f"lwep2_ao_{seed}.pt"
        config = json.loads(path.with_suffix(".json").read_text())
        if config["ext_fit"] != fit or config["published_price"] != published:
            raise ValueError(f"Neural input protocol differs from {path}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        for s in SPLITS:
            runs[s].append(predict(model, src, panel.ids(s)))
    return {s: np.mean(rows, axis=0) for s, rows in runs.items()}


def trees(panel, folder):
    import lightgbm as lgb
    from tree_exp.features_ext import ExtFeatures

    source = ExtFeatures(panel)
    predictions = {s: {} for s in SPLITS}
    for split in SPLITS:
        for label, groups in GROUPS.items():
            x, names = source.build(panel.ids(split), groups)
            scores = []
            for seed in SEEDS:
                path = folder / f"{label}{seed}_dec.lgb"
                cfg = json.loads(path.with_suffix(".json").read_text())
                if cfg["published_price"] or set(cfg["groups"]) != groups:
                    raise ValueError(f"Tree input protocol differs from {path}")
                assert cfg["target"] == ("onset" if label == "onset" else "high")
                model = lgb.Booster(model_file=str(path))
                assert model.feature_name() == names
                scores.append(model.predict(x, num_threads=1).astype(np.float32))
            predictions[split][label] = np.mean(scores, axis=0)
    return predictions


def old_scores(panel):
    """Recompute the six neural predictors and freeze the same December calibration."""
    scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        score_checkpoints(panel, RESULTS / "ADR019", folder)
        for split in SPLITS:
            rows = []
            for name in ("lw02_ao", "conv_ao"):
                if split == "val":
                    rows.append(
                        np.mean(
                            [np.load(folder / f"{name}_{k}_combined_val.npy") for k in SEEDS], axis=0
                        )
                    )
                else:
                    rows.append(np.load(folder / f"{name}_ensemble_test.npy"))
            rows.extend(
                np.load(RESULTS / "improve20" / "scores" / split / f"{m}_ensemble.npy")
                for m in ("D00-gate", "D04", "D07", "D13")
            )
            scores[split] = np.where(panel.targets(panel.ids(split))[2], -1e20, rows)
    for s in SPLITS:
        q = [percentile(ref, x) for ref, x in zip(scores["val"], scores[s])]
        yield 0.50 * q[0] + 0.25 * q[1] + 0.25 * np.mean(q[2:], axis=0)


def summarize(panel, ids, score, label, *, hourly=False, fraction=0.01, threshold=0.8):
    t, z = np.divmod(ids, panel.nz)
    prev = panel.r[t - 1, z] >= threshold
    current = panel.r[t, z] >= threshold
    score = np.where(prev, -np.inf, score)
    chosen = alarm_list(score, panel.nz, fraction=fraction, hourly=hourly)
    assert not (prev & chosen).any() and np.isfinite(score[~prev]).all()
    assert (chosen.reshape(-1, 6600).sum(1) == round(6600 * fraction)).all()
    from sklearn.metrics import average_precision_score

    hits = int((chosen & current).sum())
    events = int((current & ~prev).sum())
    return dict(
        model=label,
        hourly=hourly,
        budget=fraction,
        threshold=threshold,
        alerts=int(chosen.sum()),
        hits=hits,
        events=events,
        recall=hits / events,
        precision=hits / chosen.sum(),
        fp=int(chosen.sum() - hits),
        ap=average_precision_score(current[~prev], score[~prev]),
    ), chosen


def compare(panel, ids, masks, out):
    t, z = np.divmod(ids, panel.nz)
    r, high, prev = panel.targets(ids)
    event = high & ~prev
    abrupt = (panel.r[t - 1, z] < 0.6) & (r - panel.r[t - 1, z] >= 0.3)
    day = lambda a: a.reshape(-1, 6600).sum(1)
    daily = pd.DataFrame(dict(date=panel.time[t[::6600]].date, events=day(event)))
    for name, mask in masks.items():
        daily[name] = day(mask & event)
    daily.to_csv(out / "daily.csv", index=False)
    indices = (
        (np.random.default_rng(2408).integers(0, 59, (5000, 9))[:, :, None] + np.arange(7)) % 59
    ).reshape(5000, -1)[:, :59]
    pairs = []
    for name, mask in masks.items():
        target = "fusion_hourly" if name.endswith("_hourly") else "fusion"
        if name == target:
            continue
        delta = (daily[target] - daily[name]).to_numpy()
        boot = 100 * delta[indices].sum(1) / daily.events.to_numpy()[indices].sum(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        new = masks[target]
        pairs.append(
            dict(
                ref=name,
                target=target,
                both=(new & mask & event).sum(),
                gain=(new & ~mask & event).sum(),
                loss=(mask & ~new & event).sum(),
                jan=delta[:31].sum(),
                feb=delta[31:].sum(),
                pp=100 * delta.sum() / event.sum(),
                lo=lo,
                hi=hi,
            )
        )
    pd.DataFrame(pairs).to_csv(out / "pairs.csv", index=False)
    table = dict(time=panel.time[t[event]], zone=panel.zones[z[event]], abrupt=abrupt[event])
    table.update({k: v[event].astype(int) for k, v in masks.items()})
    pd.DataFrame(table).to_csv(out / "events.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=FOLDER / "lag")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tree-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tree_worker:
        scores = trees(Panel(), args.weights)
        np.savez(args.tree_worker, **{f"{s}_{k}": scores[s][k] for s in SPLITS for k in GROUPS})
        return
    out = args.out or Path(tempfile.mkdtemp(prefix="urbanev-fusion-"))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use a new or empty --out directory")
    print(out.resolve(), flush=True)
    panel = Panel()
    # Never switch multithreaded OpenMP runtimes in the same process on macOS.
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "trees.npz"
        subprocess.run(
            [sys.executable, __file__, "--tree-worker", cache, "--weights", args.weights],
            check=True,
            env=dict(os.environ, OMP_NUM_THREADS="1"),
        )
        with np.load(cache) as data:
            scores = {s: {k: data[f"{s}_{k}"] for k in GROUPS} for s in SPLITS}
    torch.set_num_threads(8)
    nn = neural(panel, args.weights)
    old = dict(zip(SPLITS, old_scores(panel)))
    rows, policies, masks = [], [], {}
    for split in SPLITS:
        ids = panel.ids(split)
        prev = panel.targets(ids)[2]
        scores[split]["neural"] = nn[split]
        if split == "val":
            reference = [np.where(prev, -1e20, scores[split][k]) for k in ("high", "neural")]
        part, other = contributions(*reference, scores[split]["high"], nn[split])
        fusion = part + other
        for name, score in {**scores[split], "old": old[split], "fusion": fusion}.items():
            for hourly in (False, True):
                row, mask = summarize(panel, ids, score, name, hourly=hourly)
                rows.append(dict(split=split, **row))
                if split == "test":
                    masks[name + ("_hourly" if hourly else "")] = mask
                if not hourly:
                    print(split, name, row["hits"], round(row["ap"], 5), flush=True)
        order = np.argsort(-np.where(prev, -np.inf, fusion).reshape(-1, 6600), kind="stable")
        idx = (order[:, :67] + np.arange(len(order))[:, None] * 6600).ravel()
        t, z = np.divmod(ids[idx], panel.nz)
        table = pd.DataFrame(
            dict(
                time=panel.time[t],
                zone=panel.zones[z],
                rank=np.tile(np.arange(1, 68), len(order)),
                before=panel.r[t - 1, z],
                actual=panel.r[t, z],
                onset=panel.state[t, z].astype(int),
                tree_part=part[idx],
                neural_part=other[idx],
                score=fusion[idx],
            )
        )
        table.to_csv(out / f"{split}_top67.csv", index=False)
        if split == "test":
            for tau, budget in [(0.8, 0.01), (0.8, 0.02), (0.8, 0.05), (0.7, 0.01), (0.9, 0.01)]:
                # Keep scores and December calibration fixed. Only eligibility and labels change.
                policies.append(
                    summarize(panel, ids, fusion, "fusion", fraction=budget, threshold=tau)[0]
                )
            compare(panel, ids, masks, out)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(policies).to_csv(out / "policies.csv", index=False)


if __name__ == "__main__":
    main()

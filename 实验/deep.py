"""Fit on a common uniform sample, freeze validation choices, then score the holdout."""
import argparse
import copy
import os
import time

from data import OUT, WORK, SEEDS, Panel, save_predictions
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

from networks import PatchModel, XPatch
from metrics import evaluate

BATCH = 512
EPOCHS = 5
torch.set_num_threads(int(os.environ.get("URBANEV_TORCH_THREADS", "3")))
torch.set_num_interop_threads(1)


def key_for(variant, seed):
    return f"{variant}_{seed}"


def estimate(model, variant, x):
    model.eval()
    scores, values = [], []
    with torch.inference_mode():
        for batch in x.split(1024):
            value, logit = model(batch)
            score = value if variant in ("A", "X") else logit
            scores.append(score.numpy())
            if variant != "B":
                values.append(value.numpy())
    return np.concatenate(scores), np.concatenate(values) if values else None


def estimate_panel(model, variant, panel, ids):
    scores, values = [], []
    for start in range(0, len(ids), 8192):
        x = torch.from_numpy(panel.windows(ids[start:start+8192]))
        score, val = estimate(model, variant, x)
        scores.append(score)
        if val is not None:
            values.append(val)
    return np.concatenate(scores), np.concatenate(values) if values else None


def train_epoch(model, variant, beta, optimizer, training, rng):
    x, value, y, onset = training
    model.train()
    for batch in torch.randperm(len(x), generator=rng).split(BATCH):
        vhat, logit = model(x[batch])
        mse = F.mse_loss(vhat, value[batch])
        if variant in ("A", "X"):
            loss = mse
        else:
            bce = F.binary_cross_entropy_with_logits(logit, y[batch], reduction="none")
            if variant == "D":
                bce = bce * (1. + beta * onset[batch])
            loss = bce.mean() if variant == "B" else mse + .1 * bce.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def fit_one(panel, training, monitor, variant, seed, beta):
    started = time.monotonic()
    torch.manual_seed(seed)
    model = XPatch() if variant == "X" else PatchModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    m_x, m_value, m_y, m_prev = monitor
    rng = torch.Generator().manual_seed(seed + 100)
    best = -np.inf
    best_state = None
    for epoch in range(1, EPOCHS+1):
        train_epoch(model, variant, beta, optimizer, training, rng)
        score, continuous = estimate(model, variant, m_x)
        if variant in ("A", "X"):
            criterion = -np.mean((continuous - m_value)**2)
        else:
            criterion = average_precision_score(m_y[~m_prev], score[~m_prev])
        if criterion > best:
            best, best_epoch = criterion, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    ids = panel.ids("val")
    scores, values = estimate_panel(model, variant, panel, ids)
    metrics = evaluate(panel, ids, scores, values)
    ckpt = f"{variant}_{seed}_b{beta}.pt"
    torch.save(best_state, WORK / ckpt)
    print(f"{variant} seed={seed} beta={beta} epoch={best_epoch} val new={metrics['hits']}/{metrics['onsets']} elapsed={time.monotonic()-started:.0f}s", flush=True)
    return dict(variant=variant, seed=seed, beta=beta, epoch=best_epoch, monitor=float(best),
                checkpoint=ckpt, parameters=sum(p.numel() for p in model.parameters()), **metrics)


def fit(panel):
    ids = panel.fit_ids()
    target, y, prev = panel.targets(ids)
    training = (torch.from_numpy(panel.windows(ids)), torch.tensor(target, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32), torch.tensor(y & ~prev, dtype=torch.float32))
    mids = panel.sample("val", 32768, 1249)
    mvalue, my, mprev = panel.targets(mids)
    monitor = torch.from_numpy(panel.windows(mids)), mvalue, my, mprev
    logpath = OUT / "deep_validation.csv"
    rows = []
    def run(variant, seed, beta=0):
        row = fit_one(panel, training, monitor, variant, seed, beta)
        rows.append(row)
        pd.DataFrame(rows).to_csv(logpath, index=False)
        return row
    # beta is selected once on the primary seed and then fixed for every other seed.
    primary = [run(v, SEEDS[0]) for v in ("A", "B", "C")]
    candidates = [run("D", SEEDS[0], beta) for beta in (8, 32)]
    selected = max(candidates, key=lambda r: (r["hits"], r["onset_ap"], -r["beta"]))
    locked = primary + [selected, run("X", SEEDS[0])]
    for seed in SEEDS[1:]:
        locked.extend(run(v, seed, int(selected["beta"]) if v == "D" else 0) for v in ("A","B","C","D"))
    pd.DataFrame(locked).to_csv(OUT / "deep_locked.csv", index=False)


def score_test(panel):
    for row in pd.read_csv(OUT / "deep_locked.csv").itertuples():
        model = XPatch() if row.variant == "X" else PatchModel()
        model.load_state_dict(torch.load(WORK / row.checkpoint, map_location="cpu", weights_only=True))
        scores, values = estimate_panel(model, row.variant, panel, panel.ids("test"))
        save_predictions(key_for(row.variant, row.seed), "test", scores, values)
        print(f"scored {row.variant} {row.seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "test"])
    stage = parser.parse_args().stage
    panel = Panel()
    (fit if stage == "fit" else score_test)(panel)


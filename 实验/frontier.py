"""Train a pinned author implementation and evaluate its locked one-hour forecast."""
import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import OUT, SEEDS, WINDOW, Panel
from metrics import evaluate

MODELS = ("DLinear", "Informer", "PatchTST", "TimeMixer", "iTransformer-1", "iTransformer-275")
BATCH, EPOCHS = 512, 5


def build_model(name):
    if name in ("PatchTST", "iTransformer-1", "iTransformer-275"):
        from frontier_models.patch_itrans import build_patch_itrans
        return build_patch_itrans(name.split("-")[0])
    from frontier_models.other_models import build_other
    return build_other(name)


class ForecastData:
    def __init__(self, panel):
        self.panel = panel
        self.rates = np.ascontiguousarray(panel.r, dtype=np.float32)
        self.panel_windows = np.lib.stride_tricks.sliding_window_view(
            self.rates, WINDOW, axis=0).transpose(0, 2, 1)

    def x(self, hours, device):
        return torch.from_numpy(self.panel_windows[hours - WINDOW]).to(device)


def fit_batches(ids, nz, grouped, generator):
    if grouped:
        hours, start = np.unique(ids // nz, return_index=True)
        end = np.r_[start[1:], len(ids)]
        shuffled = torch.randperm(len(hours), generator=generator).numpy()
        for group in np.array_split(shuffled, len(ids) // BATCH):
            yield np.concatenate([ids[start[k]:end[k]] for k in group])
    else:
        order = torch.randperm(len(ids), generator=generator).numpy()
        for start in range(0, len(ids), BATCH):
            yield ids[order[start:start+BATCH]]


def tensor(a, device):
    return torch.from_numpy(a).to(device)


def train_epoch(model, name, data, ids, optimizer, generator, device):
    model.train()
    for sample in fit_batches(ids, data.panel.nz, name.startswith("iTransformer"), generator):
        optimizer.zero_grad(set_to_none=True)
        hours, zones = np.divmod(sample, data.panel.nz)
        target = tensor(data.rates[hours, zones], device)
        if name == "iTransformer-275":
            unique_hours, index = np.unique(hours, return_inverse=True)
            all_zones = model(data.x(unique_hours, device))
            forecast = all_zones[tensor(index, device), tensor(zones, device)]
            F.mse_loss(forecast, target).backward()
        else:
            # Limit peak memory while keeping 512 supervised examples per update.
            micro = {"Informer": 64, "TimeMixer": 128}.get(name, len(sample))
            for k in range(0, len(sample), micro):
                x = tensor(data.panel.windows(sample[k:k+micro]), device)
                forecast = model(x)
                loss = F.mse_loss(forecast, target[k:k+micro], reduction="sum") / len(sample)
                loss.backward()
        optimizer.step()


@torch.inference_mode()
def predict(model, name, data, ids, device):
    model.eval()
    if name == "iTransformer-275":
        hours, zones = np.divmod(ids, data.panel.nz)
        unique_hours, index = np.unique(hours, return_inverse=True)
        blocks = [model(data.x(unique_hours[k:k+16], device)).cpu().numpy()
                  for k in range(0, len(unique_hours), 16)]
        values = np.concatenate(blocks)[index, zones]
    else:
        block = {"Informer": 128, "TimeMixer": 256}.get(name, 512)
        values = np.concatenate([
            model(tensor(data.panel.windows(ids[k:k+block]), device)).cpu().numpy()
            for k in range(0, len(ids), block)])
    if values.shape != (len(ids),) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} forecast")
    return values


def train_and_score(model_name, seed, device, out):
    started = time.monotonic()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(seed + 100)
    panel = Panel()
    data = ForecastData(panel)
    ids = panel.fit_ids()
    monitor = panel.sample("val", 32768, 1249)
    mvalue = panel.targets(monitor)[0]
    model = build_model(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    losses = []
    best = np.inf
    for epoch in range(1, EPOCHS + 1):
        train_epoch(model, model_name, data, ids, optimizer, generator, device)
        forecast = predict(model, model_name, data, monitor, device)
        mse = float(np.mean((forecast - mvalue)**2))
        losses.append(mse)
        if mse < best:
            best, selected = mse, epoch
            torch.save(model.state_dict(), out / "checkpoint.tmp")
            (out / "checkpoint.tmp").replace(out / "checkpoint.pt")
        print(f"{model_name} seed={seed} epoch={epoch} monitor_mse={mse:.8f} elapsed={time.monotonic()-started:.0f}s", flush=True)

    model.load_state_dict(torch.load(out / "checkpoint.pt", map_location=device, weights_only=True))
    scores = {}
    for split in ("val", "test"):
        split_ids = panel.ids(split)
        values = predict(model, model_name, data, split_ids, device)
        scores[split] = evaluate(panel, split_ids, values, values)
        if split == "test":
            np.savez_compressed(out / "test_predictions.npz", score=values)
    result = dict(model=model_name, seed=seed, best_epoch=selected, monitor_mse=losses,
                  parameters=sum(p.numel() for p in model.parameters()), fit_n=len(ids),
                  fit_ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                  device=str(device), hardware=(torch.cuda.get_device_name(device) if device.type=="cuda" else platform.machine()),
                  torch_version=str(torch.__version__), python=platform.python_version(),
                  elapsed_sec=round(time.monotonic()-started, 2), **scores)
    (out / "run.tmp").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    (out / "run.tmp").replace(out / "run.json")
    print(f"Completed {model_name} seed={seed}", flush=True)


def run(model_name, seed, device, out):
    if (out/"run.json").is_file():
        print(f"Completed results already available in {out}", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as scratch:
        staged = Path(scratch)
        train_and_score(model_name, seed, device, staged)
        try:
            staged.rename(out)
        except OSError:
            if not (out/"run.json").is_file():
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--model", choices=MODELS)
    scope.add_argument("--all", action="store_true", help="Run the six configurations and all three seeds")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu","cuda","mps"), default="cpu")
    parser.add_argument("--out", type=Path, default=OUT/"frontier_runs")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("URBANEV_TORCH_THREADS", "3")))
    torch.set_num_interop_threads(1)
    if args.all and args.seed is not None or args.model and args.seed is None:
        parser.error("Use --all or supply both --model and --seed")
    jobs = [(name, seed) for name in MODELS for seed in SEEDS] if args.all else [(args.model, args.seed)]
    for name, seed in jobs:
        run(name, seed, torch.device(args.device), args.out/f"{name}-{seed}")

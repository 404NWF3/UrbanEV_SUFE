"""Frozen ICML 2024 Timer, 672 historical hours, first hour of the next token."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path, PosixPath
from types import SimpleNamespace

import numpy as np
import torch

from data import DIGEST, OUT, Panel
from metrics import evaluate

SOURCE_REVISION = "1ff8d1afc073182e6d46022069ff32470ab47945"
CHECKPOINT_URL = ("https://drive.usercontent.google.com/download?"
                  "id=1iqeaFwIzAwQGafIB4sOrV1QeB3MkXIEp&export=download&confirm=t")
CHECKPOINT_SHA256 = "51bb603d4bbb7940913173f994ab24b86c175ffa8858377e17949863dac57d57"
STATE_SHA256 = "4d42d46b3be31de74da809838c37da02933bc76b25fc6da5fdc784e2d3271e7d"
WINDOW = 672
PATCH = 96


def sha256file(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_state(state):
    """The model-only digest is independent of the installed PyTorch serializer."""
    h = hashlib.sha256()
    for key in sorted(state):
        value = state[key].contiguous().numpy()
        h.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode() + b"\n")
        h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def prepare(checkpoint, dest):
    if sha256file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Unexpected Timer forecast checkpoint SHA-256")
    from numpy.core.multiarray import scalar
    allowed = [PosixPath, (scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("f8"))]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    if not all(key.startswith("model.") for key in state):
        raise ValueError("Unexpected model state dictionary")
    weights = {key.removeprefix("model."): t for key, t in state.items()}
    if digest_state(weights) != STATE_SHA256:
        raise ValueError("Unexpected Timer tensor digest")
    with dest.open("wb") as stream:
        torch.save(weights, stream)


def load_model(weights, device):
    # Keep the upstream package names and source files byte-identical in this process.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "frontier_models" / "official_timer"))
    from models.Timer import Model
    config = SimpleNamespace(
        task_name="forecast", ckpt_path="", patch_len=PATCH, d_model=1024, d_ff=2048,
        e_layers=8, n_heads=8, dropout=0.1, output_attention=False, factor=3, activation="gelu",
    )
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    if digest_state(state) != STATE_SHA256:
        raise ValueError("Timer model-only weights do not match the official release")
    model = Model(config)
    model.backbone.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def score(args):
    started = time.monotonic()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    if "URBANEV_TORCH_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["URBANEV_TORCH_THREADS"]))
    device = torch.device(args.device)
    panel = Panel()
    ids = panel.ids("test")
    first_target_time = int(ids[0] // panel.nz)
    if first_target_time < WINDOW:
        raise ValueError("Insufficient observed history for the first target")
    windows = np.lib.stride_tricks.sliding_window_view(
        np.ascontiguousarray(panel.r.T, dtype=np.float32), WINDOW, axis=1
    )
    model = load_model(args.weights, device)
    result = np.empty(len(ids), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(ids), args.batch_size):
            times, zones = np.divmod(ids[i:i + args.batch_size], panel.nz)
            history = torch.from_numpy(windows[zones, times - WINDOW]).to(device)
            # The authors' output includes one predicted patch per historical patch.
            # Their evaluation takes the last 96 outputs for the next (unseen) patch.
            output = model(history.unsqueeze(-1), None, None, None)
            result[i:i + len(times)] = output[:, -PATCH, 0].cpu().numpy()
            if i % (args.batch_size * 100) == 0:
                print(f"Timer {i + len(times)}/{len(ids)}", flush=True)
    test = evaluate(panel, ids, result, result)
    metadata = {
        "model": "Timer (ICML 2024) frozen Timer_forecast_1.0",
        "source_revision": SOURCE_REVISION, "checkpoint_url": CHECKPOINT_URL,
        "checkpoint_sha256": CHECKPOINT_SHA256, "state_sha256": STATE_SHA256,
        "packed_file_sha256": sha256file(args.weights), "data_sha256": DIGEST,
        "history_hours": WINDOW, "input_tokens": WINDOW // PATCH, "patch_hours": PATCH,
        "output_token_hours": PATCH, "scored_horizon_hours": 1, "stride_hours": 1,
        "training_examples": 0, "parameters": sum(p.numel() for p in model.parameters()),
        "test_observations": len(ids), "test_first_target": str(panel.time[first_target_time]),
        "test_last_target": str(panel.time[ids[-1] // panel.nz]), "test": test,
        "device": str(device), "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()),
        "torch": str(torch.__version__), "numpy": np.__version__, "python": platform.python_version(),
        "cuda": torch.version.cuda, "dtype": "float32", "batch_size": args.batch_size,
        "cpu_threads": torch.get_num_threads(), "elapsed_seconds": time.monotonic() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    temp = args.out / ".test_predictions.npz"
    np.savez_compressed(temp, score=result)
    temp.replace(args.out / "test_predictions.npz")
    temp = args.out / ".run.json"
    temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.out / "run.json")
    print(json.dumps(test, ensure_ascii=False), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    copy = stages.add_parser("prepare", help="Extract and verify the original model parameters")
    copy.add_argument("checkpoint", type=Path)
    copy.add_argument("dest", type=Path)
    run = stages.add_parser("score", help="Evaluate the full test set without fitting")
    run.add_argument("--weights", required=True, type=Path)
    run.add_argument("--device", default="cpu")
    run.add_argument("--batch-size", type=int, default=256)
    run.add_argument("--out", type=Path, default=OUT / "timer_zeroshot")
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(args.checkpoint, args.dest)
    else:
        score(args)


if __name__ == "__main__":
    main()

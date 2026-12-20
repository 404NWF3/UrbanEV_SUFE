"""Train or replay just the four original components used by ADR-019."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import RESULTS, SEEDS, WINDOW, Panel
from improve20 import arch, extensions, losses
from metrics import evaluate

ROOT = RESULTS / "improve20"
COMPONENTS = {0: losses, 4: losses, 7: arch, 13: extensions}
EPOCHS, BATCH = 8, 1024


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temp.replace(path)


class Batches:
    def __init__(self, panel, i, device):
        self.panel, self.device = panel, device
        self.r = torch.as_tensor(panel.r, device=device, dtype=torch.float32)
        self.state = torch.as_tensor(panel.state, device=device)
        self.window = self.r.T.contiguous().unfold(1,WINDOW,1)
        self.hour = torch.as_tensor(panel.time.hour.to_numpy(), device=device)
        self.dow = torch.as_tensor(panel.time.dayofweek.to_numpy(), device=device)
        self.cap = torch.as_tensor(panel.capacity, device=device, dtype=torch.float32)

    def batch(self, ids, training):
        t, z = ids // self.panel.nz, ids % self.panel.nz
        x = self.window[z, t-WINDOW]
        known = dict(prev=self.state[t-1,z], t=t, zone=z, hour=self.hour[t],
                     dow=self.dow[t], capacity=self.cap[z])
        labels = {}
        if training:
            high = self.state[t,z]
            labels = dict(high=high, onset=high & ~known["prev"], rate=self.r[t,z])
        return x,known,labels


@torch.inference_mode()
def predict(model, lib, i, batches, ids):
    model.eval()
    scores = []
    for chunk in torch.as_tensor(ids, device=batches.device).split(1024):
        x, ctx, _ = batches.batch(chunk,False)
        score = lib.score(i,model(x,ctx),x,ctx)
        scores.append(score.cpu().numpy())
    score = np.concatenate(scores).astype(np.float32,copy=False)
    if score.shape != ids.shape or not np.isfinite(score).all():
        raise ValueError(f"Invalid forecast D{i:02d}")
    return score


def fit(i, seed, panel, device, out):
    if (out/"fit.json").is_file():
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    lib = COMPONENTS[i]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+100)
    model = lib.build(i,panel).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    batches = Batches(panel,i,device)
    tr,va = panel.ids("train"),panel.ids("val")
    ids = torch.as_tensor(tr,device=device)
    origin = time.monotonic()
    best, trace = None,[]
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".fit-") as tmp:
        stage = Path(tmp)
        for epoch in range(1,EPOCHS+1):
            model.train()
            for k in torch.randperm(len(ids),generator=rng).to(device).split(BATCH):
                x,ctx,labels = batches.batch(ids[k],True)
                optimizer.zero_grad(set_to_none=True)
                output = model(x,ctx)
                loss = lib.loss(i,output,x,{**ctx,**labels})
                loss.backward()
                optimizer.step()
            score = predict(model,lib,i,batches,va)
            met = evaluate(panel,va,score)
            key = (met["hits"],met["onset_ap"],met["precision"])
            trace.append(dict(epoch=epoch,**met))
            if best is None or key>best:
                best, selected = key,epoch
                torch.save(model.state_dict(),stage/"model.pt")
                np.save(stage/"val.npy",score)
            print(f"D{i:02d} {seed} epoch {epoch} val_hits={met['hits']} elapsed={time.monotonic()-origin:.1f}",flush=True)
        write_json(stage/"fit.json",dict(direction=i,seed=seed,epoch=selected,lr=.002,trace=trace,n_train=len(tr),
                   parameters=sum(p.numel() for p in model.parameters()),elapsed=time.monotonic()-origin,
                   device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu",torch=str(torch.__version__)))
        stage.rename(out)


def component_scores(panel, direction, runs, device):
    """Average the three seeds before gating. Model selection is complete at this point."""
    lib = COMPONENTS[direction]
    batches = Batches(panel, direction, device)
    scores = {"val": [], "test": []}
    for seed in SEEDS:
        folder = runs / f"d{direction:02d}_{seed}"
        record = json.loads((folder / "fit.json").read_text())
        if (record["direction"], record["seed"]) != (direction, seed):
            raise ValueError(f"Wrong checkpoint metadata in {folder}")
        model = lib.build(direction, panel).to(device)
        model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
        for split, values in scores.items():
            values.append(predict(model, lib, direction, batches, panel.ids(split)))
    for split, values in scores.items():
        score = np.mean(values, axis=0)
        if direction == 0:
            score = np.where(panel.targets(panel.ids(split))[2], -1e20, score)
        yield split, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Fit all twelve checkpoints first")
    parser.add_argument("--out", type=Path, required=True, help="New folder for four score pairs")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    panel, device = Panel(), torch.device(args.device)
    runs = (args.out if args.train else ROOT) / "runs"
    for direction in COMPONENTS:
        if args.train:
            for seed in SEEDS:
                fit(direction, seed, panel, device, runs / f"d{direction:02d}_{seed}")
        name = "D00-gate" if direction == 0 else f"D{direction:02d}"
        for split, score in component_scores(panel, direction, runs, device):
            target = args.out / "scores" / split
            target.mkdir(parents=True, exist_ok=True)
            filename = f"{name}_ensemble.npy"
            np.save(target / filename, score)
            old = np.load(ROOT / "scores" / split / filename)
            ids = panel.ids(split)
            print(name, split, "hits (replay / archived)",
                  evaluate(panel, ids, score)["hits"], evaluate(panel, ids, old)["hits"])


if __name__ == "__main__":
    main()

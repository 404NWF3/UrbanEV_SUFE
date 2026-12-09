"""Chronological experiment with separate validation-lock and test commands."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import OUT, SEEDS, WINDOW, Panel
from metrics import evaluate

ROOT = OUT/"improve20"
EPOCHS, BATCH = 8, 1024


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temp.replace(path)


def module(i):
    name = "losses" if i <= 6 else "arch" if i <= 12 else "extensions" if i <= 16 else "recipe"
    return importlib.import_module("improve20."+name)


class Batches:
    def __init__(self, panel, i, device):
        self.panel, self.device = panel, device
        self.r = torch.as_tensor(panel.r, device=device, dtype=torch.float32)
        self.state = torch.as_tensor(panel.state, device=device)
        self.window = self.r.T.contiguous().unfold(1,WINDOW,1)
        self.hour = torch.as_tensor(panel.time.hour.to_numpy(), device=device)
        self.dow = torch.as_tensor(panel.time.dayofweek.to_numpy(), device=device)
        self.cap = torch.as_tensor(panel.capacity, device=device, dtype=torch.float32)
        self.teacher = None
        if i == 16:
            path = ROOT/"trees"/"teacher_onset_oof.npy"
            self.teacher = torch.as_tensor(np.load(path),device=device)

    def batch(self, ids, training):
        t, z = ids // self.panel.nz, ids % self.panel.nz
        x = self.window[z, t-WINDOW]
        known = dict(prev=self.state[t-1,z], t=t, zone=z, hour=self.hour[t],
                     dow=self.dow[t], capacity=self.cap[z])
        labels = {}
        if training:
            high = self.state[t,z]
            labels = dict(high=high, onset=high & ~known["prev"], rate=self.r[t,z])
            if self.teacher is not None:
                labels["teacher"] = self.teacher[ids]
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


def fit(i, seed, panel, device, out, refine=False):
    if (out/"fit.json").is_file():
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    lib = module(i)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+100)
    model = lib.build(i,panel).to(device)
    epochs = 20 if refine else EPOCHS
    lr = .0003 if i==22 else (.001 if refine else .002)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0001) if refine else None
    batches = Batches(panel,i,device)
    tr,va = panel.ids("train"),panel.ids("val")
    ids = torch.as_tensor(tr,device=device)
    origin = time.monotonic()
    best, trace = None,[]
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".fit-") as tmp:
        stage = Path(tmp)
        for epoch in range(1,epochs+1):
            model.train()
            for k in torch.randperm(len(ids),generator=rng).to(device).split(BATCH):
                x,ctx,labels = batches.batch(ids[k],True)
                optimizer.zero_grad(set_to_none=True)
                output = model(x,ctx)
                loss = lib.loss(i,output,x,{**ctx,**labels})
                loss.backward()
                if i==22:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
                optimizer.step()
            if schedule is not None:
                schedule.step()
            score = predict(model,lib,i,batches,va)
            met = evaluate(panel,va,score,score if i>=17 else None)
            key = (-met["rmse"],) if i>=17 else (met["hits"],met["onset_ap"],met["precision"])
            trace.append(dict(epoch=epoch,**met))
            if best is None or key>best:
                best, selected = key,epoch
                torch.save(model.state_dict(),stage/"model.pt")
                np.save(stage/"val.npy",score)
            print(f"D{i:02d} {seed} epoch {epoch} val_hits={met['hits']} elapsed={time.monotonic()-origin:.1f}",flush=True)
        write_json(stage/"fit.json",dict(direction=i,seed=seed,epoch=selected,refine=refine,lr=lr,trace=trace,n_train=len(tr),
                   parameters=sum(p.numel() for p in model.parameters()),elapsed=time.monotonic()-origin,
                   device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu",torch=str(torch.__version__)))
        stage.rename(out)


def test(i,seed,panel,device,out):
    lock_path = ROOT/"selection.json"
    lock = json.loads(lock_path.read_text())
    key = out.name
    for filename, mapping in (("model.pt","weight_hashes"),("val.npy","validation_hashes")):
        if hashlib.sha256((out/filename).read_bytes()).hexdigest() != lock[mapping][key]:
            raise ValueError(f"Changed model or validation scores for {key}")
    if hashlib.sha256((out/"fit.json").read_bytes()).hexdigest()!=lock["fit_hashes"][key]:
        raise ValueError("Training record does not match validation lock")
    lib = module(i)
    model = lib.build(i,panel).to(device)
    model.load_state_dict(torch.load(out/"model.pt",map_location=device,weights_only=True))
    scores = predict(model,lib,i,Batches(panel,i,device),panel.ids("test"))
    tmp=out/"scoring.npy"
    np.save(tmp,scores); tmp.replace(out/"test.npy")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["fit","refit","test"])
    ap.add_argument("direction",type=int)
    ap.add_argument("seed",type=int,choices=SEEDS)
    ap.add_argument("--device",default="cuda")
    args=ap.parse_args()
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK","2")))
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    destination=ROOT/"runs"/f"d{args.direction:02d}_{args.seed}"
    if args.stage=="refit":
        destination=destination.with_name(destination.name+"_refined")
    if args.stage=="test":
        lock=json.loads((ROOT/"selection.json").read_text())
        if lock["refined"].get(str(args.direction),False):
            destination=destination.with_name(destination.name+"_refined")
        test(args.direction,args.seed,Panel(),torch.device(args.device),destination)
    else:
        fit(args.direction,args.seed,Panel(),torch.device(args.device),destination,args.stage=="refit")

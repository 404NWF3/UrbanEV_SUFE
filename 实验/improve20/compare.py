"""Validation-only ranking and locked evaluation. One score per region and hour."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data import OUT, Panel, SEEDS
from metrics import evaluate

DEST=OUT/"improve20"
NAMES=[f"D{i:02d}" for i in range(21)]
NEURAL=[i for i in range(21) if i!=15] + [22]
TREES=("GB-H","GB-H-gate","GB-E","GB-Eplus")


def tag(i):
    return "R17-top1" if i==22 else f"D{i:02d}"


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(i,seed,refined=False):
    return DEST/"runs"/(f"d{i:02d}_{seed}"+("_refined" if refined else ""))


def quality(m):
    return (m["hits"],m["onset_ap"],m["precision"])


def measure(panel,split,score,reg=False):
    return evaluate(panel,panel.ids(split),score,score if reg else None)


def network(i,split,refined=False):
    scores={str(s):np.load(run(i,s,refined)/f"{split}.npy") for s in SEEDS}
    scores["ensemble"]=np.stack(list(scores.values())).mean(0)
    return scores


def tree_scores(panel,split):
    with np.load(DEST/"trees"/f"{split}.npz") as f:
        high, onset = f["high"], f["onset"]
    prev=panel.targets(panel.ids(split))[2]
    return dict(zip(TREES,(high,np.where(prev,0.,high),onset,np.load(DEST/"trees"/f"enriched_{split}.npy"))))


def cdf(reference,x):
    ref=np.sort(reference)
    lo,hi=ref.searchsorted(x,"left"),ref.searchsorted(x,"right")
    return ((lo+hi)/(2.*len(ref))).astype(np.float32)


def mix(a,b,na,nb,alpha):
    if alpha==0:
        return b
    if alpha==1:
        return a
    return (alpha*na+(1-alpha)*nb).astype(np.float32)


def val_refine(panel):
    ranking=[]
    for i in [*range(1,15),16]:
        m=measure(panel,"val",network(i,"val")["ensemble"])
        ranking.append(dict(direction=i,hits=m["hits"],onset_ap=m["onset_ap"],precision=m["precision"]))
    ranking.sort(key=quality,reverse=True)
    ids=[r["direction"] for r in ranking[:2]]
    write(DEST/"refine_plan.json",dict(ranking=ranking,directions=ids))
    print(ids)


def select(panel):
    refinements=read(DEST/"refine_plan.json")["directions"]
    refined={}; averages={}; metrics={}; trial=[]
    for i in NEURAL:
        key=tag(i)
        a=network(i,"val")["ensemble"]
        m=measure(panel,"val",a,i>=17)
        if i in refinements:
            b=network(i,"val",True)["ensemble"]
            alt=measure(panel,"val",b)
            refined[str(i)]=quality(alt)>quality(m)
            trial.append(dict(direction=i,base=m,refined=alt,retained=refined[str(i)]))
            if refined[str(i)]:
                a,m=b,alt
        averages[key],metrics[key]=a,m
    trees=tree_scores(panel,"val")
    metrics.update({k:measure(panel,"val",v) for k,v in trees.items()})
    modes=[(k,False) for k in averages]
    prev=panel.targets(panel.ids("val"))[2]
    neural_grid=[(k,g,metrics[k]) for k,g in modes]
    neural_grid.extend((k,True,measure(panel,"val",np.where(prev,-1e20,averages[k]))) for k,_ in modes)
    base,gate,_=max(neural_grid,key=lambda item:quality(item[2]))
    for label in ("D00","D01"):
        metrics[label+"-gate"]=next(m for k,g,m in neural_grid if k==label and g)
    a=np.where(prev,-1e20,averages[base]) if gate else averages[base]
    na=cdf(a,a)
    candidates=[]
    for tree,b in trees.items():
        nb=cdf(b,b)
        for alpha in np.arange(11)/10:
            score=mix(a,b,na,nb,alpha)
            m=measure(panel,"val",score)
            candidates.append(dict(neural=base,gate_neural=gate,tree=tree,alpha=float(alpha),**m))
    winner=max(candidates,key=quality)
    eligible=[r for r in candidates if r["precision"]>=.80]
    if not eligible:
        raise ValueError("No validation operating point reaches 80% precision")
    balanced=max(eligible,key=quality)
    metrics["D15"]=winner
    # Gate-only comparison and mixed operating point are secondary controls.
    # Prefer a standalone model at a tie with an equivalent fusion endpoint.
    primary=max(metrics,key=lambda k:quality(metrics[k]))
    lock=dict(locked_at_utc=datetime.now(timezone.utc).isoformat(),winner=primary,fusion=winner,precision80=balanced,refined=refined,
              refinement=trial,validation={k:{x:v[x] for x in ("hits","onset_ap","precision")} for k,v in metrics.items()},
              protocol_sha256=sha(Path(__file__).with_name("protocol.json")),fit_hashes={},weight_hashes={},validation_hashes={})
    for i in NEURAL:
        for seed in SEEDS:
            path=run(i,seed,refined.get(str(i),False))
            for name,target in (("fit.json","fit_hashes"),("model.pt","weight_hashes"),("val.npy","validation_hashes")):
                lock[target][path.name]=sha(path/name)
    lock["tree_validation_hashes"]={f:sha(DEST/"trees"/f) for f in ("val.npz","enriched_val.npy")}
    pd.DataFrame([dict(neural=k,gate=g,**m) for k,g,m in neural_grid]).to_csv(DEST/"neural_fusion_validation.csv",index=False)
    write(DEST/"selection.json",lock)
    pd.DataFrame(candidates).to_csv(DEST/"fusion_validation.csv",index=False)
    print(primary,base,winner["tree"],winner["alpha"],balanced["tree"],balanced["alpha"])


def store_score(dest,score,source=None):
    if source:
        if dest.exists():
            if os.path.samefile(source,dest):
                return
            dest.unlink()
        os.link(source,dest)
    else:
        np.save(dest,score)


def summarize(panel):
    lock=read(DEST/"selection.json")
    assert sha(Path(__file__).with_name("protocol.json"))==lock["protocol_sha256"]
    rows=[]
    for split in ("val","test"):
        folder=DEST/"scores"/split
        folder.mkdir(parents=True,exist_ok=True)
        prev=panel.targets(panel.ids(split))[2]
        def add(name,seed,score,source=None,reg=False):
            store_score(folder/f"{name}_{seed}.npy",score,source)
            rows.append(dict(split=split,model=name,seed=seed,**measure(panel,split,score,reg)))
        for i in NEURAL:
            r=lock["refined"].get(str(i),False)
            for seed,score in network(i,split,r).items():
                path=run(i,int(seed),r)/f"{split}.npy" if seed!="ensemble" else None
                add(tag(i),seed,score,path,i>=17)
                if i in (0,1) and seed=="ensemble":
                    add(tag(i)+"-gate",seed,np.where(prev,-1e20,score))
        trees=tree_scores(panel,split)
        for name,score in trees.items():
            add(name,"ensemble",score)
        for name,key in (("D15","fusion"),("D15-prec80","precision80")):
            cfg=lock[key]
            for seed in (["ensemble"] if name=="D15-prec80" else [*map(str,SEEDS),"ensemble"]):
                f=f"{cfg['neural']}_{seed}.npy"
                a=np.load(folder/f); b=trees[cfg["tree"]]
                va=np.load(DEST/"scores"/"val"/f)
                vb=np.load(DEST/"scores"/"val"/f"{cfg['tree']}_ensemble.npy")
                if cfg["gate_neural"]:
                    a=np.where(prev,-1e20,a)
                    va=np.where(panel.targets(panel.ids("val"))[2],-1e20,va)
                add(name,seed,mix(a,b,cdf(va,a),cdf(vb,b),cfg["alpha"]))
    pd.DataFrame(rows).to_csv(DEST/"metrics.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("refine","lock","summary"))
    mode=ap.parse_args().stage
    {"refine":val_refine,"lock":select,"summary":summarize}[mode](Panel())

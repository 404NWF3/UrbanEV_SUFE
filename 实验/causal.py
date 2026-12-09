"""Reconstruct on-the-hour station counts with backward-looking as-of observations."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import zipfile

from data import DATA, OUT, WORK, FIT_SIZE, TAU, WINDOW, Panel
import numpy as np
import pandas as pd

RAW_PANEL = DATA / "causal_hourly.npz"
MIRROR = "https://drive.google.com/file/d/1OEpo-XDocd33aK3MbgDt9S5bcqwiAFPQ/view"


def reconstruct(archive):
    p = Panel()
    info = pd.read_csv(DATA/"inf.csv").set_index("station_id")
    now = p.time.to_numpy().astype("datetime64[s]").astype(np.int64)
    count = np.zeros_like(p.r)
    matched = np.zeros_like(p.r,dtype=np.int16)
    exact = np.zeros_like(matched)
    manifest = hashlib.sha256()
    raw_rows = invalid_rows = 0
    with zipfile.ZipFile(archive) as z:
        members = {Path(n.filename).stem:n for n in z.infolist()
                   if "_station-raw/charge_5min/" in n.filename and n.filename.endswith(".csv")}
        assert all(str(s) in members for s in info.index)
        for i,s in enumerate(info.itertuples(),1):
            member = members[str(s.Index)]
            manifest.update(f"{s.Index},{member.CRC:08x},{member.file_size}\n".encode("ascii"))
            with z.open(member) as f:
                frame = pd.read_csv(f,usecols=["time","busy"])
            times = pd.to_datetime(frame.time,format="mixed",errors="coerce")
            busy = pd.to_numeric(frame.busy,errors="coerce").to_numpy(dtype=float)
            valid = times.notna() & np.isfinite(busy) & (busy>=0) & (busy<=s.charge_count)
            raw_rows += len(frame)
            invalid_rows += int((~valid).sum())
            t = times[valid].to_numpy().astype("datetime64[s]").astype(np.int64)
            b = busy[valid]
            if not len(t):
                continue
            order = np.argsort(t,kind="stable")
            t,b=t[order],b[order]
            last = np.searchsorted(t, now, side="right")-1
            safe = np.maximum(last,0)
            age = now-t[safe]
            good = (last>=0) & (age<=3600)
            zidx = np.searchsorted(p.zones, s.TAZID)
            count[good,zidx] += b[safe[good]]
            matched[:,zidx] += good
            exact[:,zidx] += good & (age==0)
            if i%250==0:print(f"reconstructed {i}/{len(info)} stations",flush=True)
    known = matched == p.stations
    busy = np.where(known,count,np.nan)
    np.savez_compressed(RAW_PANEL,busy=busy,exact=(exact==p.stations),zones=p.zones)
    meta = dict(source=MIRROR,member_manifest_sha256=manifest.hexdigest(),
                derived_sha256=hashlib.sha256(RAW_PANEL.read_bytes()).hexdigest(),stations=len(info),
                raw_rows=raw_rows,invalid_timestamp_or_count=invalid_rows,known_zone_hours=int(known.sum()),
                exact_zone_hours=int((exact==p.stations).sum()),total_zone_hours=int(known.size))
    (OUT/"causal_source.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(meta,flush=True)


def assess():
    from deep import PatchModel, estimate_panel, train_epoch
    from metrics import ap, alarm_counts
    import torch
    public = Panel()
    raw = copy.copy(public)
    meta=json.loads((OUT/"causal_source.json").read_text(encoding="utf-8"))
    if "derived_sha256" in meta and hashlib.sha256(RAW_PANEL.read_bytes()).hexdigest()!=meta["derived_sha256"]:
        raise ValueError("Derived hourly panel does not match its provenance record")
    with np.load(RAW_PANEL) as derived:
        assert np.array_equal(derived["zones"],public.zones)
        raw.r = derived["busy"]/public.capacity
        exact = derived["exact"]
    raw.state = raw.r>=TAU
    raw.window_view = np.lib.stride_tricks.sliding_window_view(
        np.ascontiguousarray(raw.r.T,dtype=np.float32), WINDOW, axis=1)
    known = np.isfinite(raw.r)
    # Require a complete 168-hour input and a valid target; no forward fill beyond 60 min.
    complete = np.zeros_like(known)
    complete[WINDOW:] = np.lib.stride_tricks.sliding_window_view(known,WINDOW+1,axis=0).all(axis=2)
    eligible = {}
    coverage = []
    for split in raw.bounds:
        ids=raw.ids(split)
        sel=ids[complete.ravel()[ids]]
        eligible[split]=sel
        j,z=np.divmod(sel,raw.nz)
        rv,ry,rprev=raw.targets(sel)
        pv,py,pprev=public.targets(sel)
        coverage.append(dict(split=split, eligible=len(sel), all_n=len(ids), zones=len(np.unique(z)),
                      exact_targets=int(exact[j,z].sum()), positive=ry.sum(), onsets=(ry&~rprev).sum(),
                      published_positive=py.sum(),published_onsets=(py&~pprev).sum(),
                      state_agreement=(ry==py).mean(), rate_mae=abs(rv-pv).mean()))
    pd.DataFrame(coverage).to_csv(OUT/"causal_coverage.csv",index=False)
    train=np.sort(np.random.default_rng(1248).choice(eligible["train"],min(FIT_SIZE,len(eligible["train"])),replace=False))
    v,y,prev=raw.targets(train)
    training=(torch.from_numpy(raw.windows(train)),torch.tensor(v,dtype=torch.float32),
              torch.tensor(y,dtype=torch.float32),torch.tensor(y&~prev,dtype=torch.float32))
    ids=eligible["test"]
    day=(ids//raw.nz)//24
    bounds=np.r_[0,1+np.flatnonzero(np.diff(day)),len(day)]
    run=[]
    def record(source,variant,score,panel):
        vv,yy,old=panel.targets(ids)
        mask=np.zeros(len(ids),dtype=bool)
        for a,b in zip(bounds[:-1],bounds[1:]):
            k=int(np.floor((b-a)*.01))
            mask[a+np.argsort(-score[a:b],kind="stable")[:k]]=True
        stats=alarm_counts(yy,old,mask)
        run.append(dict(source=source,model=variant,n=len(ids),ap=ap(yy,score),
                        onset_ap=ap(yy[~old],score[~old]),**stats))
    config=pd.read_csv(OUT/"deep_locked.csv")
    for row in config[(config.seed==17)&config.variant.isin(["A","C","D"])].itertuples():
        variant=row.variant
        with np.load(WORK/f"{variant}_17-test.npz") as a:
            oldscore=a["score"][ids-public.ids("test")[0]]
        record("published",variant,oldscore,public)
        fixed=PatchModel()
        fixed.load_state_dict(torch.load(WORK/row.checkpoint,map_location="cpu",weights_only=True))
        fixed_score,_=estimate_panel(fixed,variant,raw,ids)
        record("frozen_on_past",variant,fixed_score,raw)
        torch.manual_seed(17)
        model=PatchModel()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
        rng=torch.Generator().manual_seed(117)
        for _ in range(int(row.epoch)):
            train_epoch(model,variant,row.beta,optimizer,training,rng)
        score,_=estimate_panel(model,variant,raw,ids)
        record("past_only",variant,score,raw)
    pd.DataFrame(run).to_csv(OUT/"causal_comparison.csv",index=False)
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)
    print(pd.DataFrame(run).round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,help="Author ZIP containing the original station CSV files")
    args=parser.parse_args()
    if args.archive:
        reconstruct(args.archive)
    assess()


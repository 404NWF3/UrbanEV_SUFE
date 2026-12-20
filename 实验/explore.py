"""Panel diagnostics. Every split is defined by the target timestamp."""
import json
from data import RESULTS, Panel, TAU, DIGEST, WINDOW
import numpy as np
import pandas as pd

OUT = RESULTS / "分析"
OUT.mkdir(parents=True, exist_ok=True)
p = Panel()
audit = dict(sha256=DIGEST, hours=len(p.time), zones=p.nz, stations=int(p.stations.sum()),
             capacity=int(p.capacity.sum()), raw_max=float(p.occ.max()), zones_reach_capacity=int((p.r.max(0)==1).sum()),
             positives=int(p.state.sum()), cells=p.r.size, fit_sample=len(p.fit_ids()))
rows, buckets, correlations, curves, levels = [], [], [], [], []
for name in p.bounds:
    ids = p.ids(name)
    v, y, old = p.targets(ids)
    j, z = np.divmod(ids, p.nz)
    now = p.r[j-1,z]
    onset = y & ~old
    zones_with_onsets = np.bincount(z[onset], minlength=p.nz)
    rows.append(dict(split=name, n=len(y), mean=v.mean(), median=np.median(v),
               p90=np.quantile(v,.9), p95=np.quantile(v,.95), p99=np.quantile(v,.99),
               positive=y.sum(), previous=old.sum(), positive_pct=y.mean()*100,
               stay_normal=(~old & ~y).sum(), onset=onset.sum(), recovery=(old & ~y).sum(),
               persistent=(old & y).sum(), onset_regions=(zones_with_onsets>0).sum(),
               top10_onset_share=np.sort(zones_with_onsets)[-10:].sum()/onset.sum()))
    for label, a, b in (("0-.4",0,.4),(".4-.6",.4,.6),(".6-.8",.6,TAU)):
        mask = (now>=a) & (now<b)
        buckets.append(dict(split=name, band=label,n=mask.sum(), onset=onset[mask].sum(),
                            risk=onset[mask].mean()))
    for lag in range(1, WINDOW + 1):
        if name == "val" and lag not in (1, 24, 168):
            continue
        row = dict(split=name, lag=lag, correlation=np.corrcoef(v, p.r[j-lag, z])[0, 1])
        if lag in (1, 24, 168):
            correlations.append(row)
        if name != "val":
            curves.append(row)
    if name != "val":
        edges = [0., .4, .6, .7, TAU, .9, 1.]
        for lo, hi in zip(edges, edges[1:]):
            mask = (now >= lo) & ((now <= hi) if hi == 1 else (now < hi))
            label = f"[{lo:g},{hi})" if hi < 1 else "[0.9,1.0]"
            levels.append(dict(split=name, bin=label, n=mask.sum(), next_high=y[mask].sum(),
                               prob_pct=100 * y[mask].mean()))
pd.DataFrame(curves).to_csv(OUT / "autocorrelation_full.csv", index=False)
pd.DataFrame(levels).to_csv(OUT / "transition_by_level.csv", index=False)
pd.DataFrame(rows).to_csv(OUT / "split_eda.csv", index=False)
pd.DataFrame(buckets).to_csv(OUT / "threshold_distance.csv", index=False)
pd.DataFrame(correlations).to_csv(OUT / "autocorrelation.csv", index=False)

records = []
for z, zone in enumerate(p.zones):
    flags = p.state[:, z].astype(int)
    changes = np.diff(np.r_[0, flags, 0])
    for lo, hi in zip(np.flatnonzero(changes==1), np.flatnonzero(changes==-1)):
        records.append(dict(zone=zone, start=p.time[lo], length=int(hi-lo),
                            censored=bool(lo==0 or hi==len(flags))))
runs = pd.DataFrame(records)
complete = runs.loc[~runs.censored, "length"]
audit["runs"] = dict(all=len(runs), boundary=int(runs.censored.sum()), complete=len(complete),
                     single=int((complete==1).sum()), median=float(complete.median()),
                     p90=float(complete.quantile(.9)), long24=int((complete>=24).sum()),
                     max=int(complete.max()))
(OUT / "data_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
print(pd.DataFrame(rows).to_string(index=False), flush=True)
print(audit["runs"], flush=True)


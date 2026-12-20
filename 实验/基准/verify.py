"""Independent re-count of test events, AP (including ties), and daily alarm budgets."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("URBANEV_BASELINE_OUT", ROOT / "结果/基准"))
work = Path(os.environ.get("URBANEV_WORK",str(Path(tempfile.gettempdir())/"urbanev-hourly-1248-v1")))
occ = pd.read_csv(ROOT/"数据/occupancy.csv",index_col=0,parse_dates=True)
occ.columns=occ.columns.astype(int)
occ=occ.sort_index(axis=1)
cap=pd.read_csv(ROOT/"数据/inf.csv").groupby("TAZID").charge_count.sum()
ratio=occ.div(cap.loc[occ.columns],axis="columns")
flags=ratio.ge(.8)
before=flags.shift(1).loc["2023-01-01":].to_numpy(dtype=bool).ravel()
y=flags.loc["2023-01-01":].to_numpy().ravel()
r=ratio.loc["2023-01-01":].to_numpy().ravel()
new=y & ~before
assert (len(y),int(y.sum()),int(new.sum()))==(389400,6456,993)
assert len(ratio)==4344 and ratio.size==1194600 and int(flags.sum().sum())==20385


def exact_ap(label,score):
    # Visit all observations tied at a threshold together.
    i=np.argsort(-score,kind="stable")
    ordered=score[i]
    cut=np.r_[np.flatnonzero(np.diff(ordered)!=0),len(label)-1]
    tp=np.cumsum(label[i],dtype=np.int64)[cut]
    return np.sum(np.diff(np.r_[0,tp])*tp/(1.+cut))/label.sum()


table=pd.read_csv(OUT/"test_metrics.csv")
for row in table.itertuples():
    with np.load(work/f"{row.model}-test.npz") as prediction:
        score=prediction["score"]
        assert np.isclose(exact_ap(y,score),row.ap,atol=1e-11)
        assert np.isclose(exact_ap(y[~before],score[~before]),row.onset_ap,atol=1e-11)
        if "continuous" in prediction:
            error=prediction["continuous"].astype(np.float64)-r
            assert np.isclose(row.rmse,np.sqrt(np.dot(error,error)/len(error)))
            assert np.isclose(row.mae,np.mean(np.abs(error)))
        hits=false=0
        for i in range(0,len(score),6600):
            # pandas nlargest has an independent tie-handling implementation.
            top=pd.Series(score[i:i+6600]).nlargest(66,keep="first").index.to_numpy()+i
            hits+=int(new[top].sum())
            false+=int((~y[top]).sum())
        assert hits==row.hits and false==row.fp and row.alerts==59*66
        assert np.isclose(row.onset_recall,hits/993)
        assert np.isclose(row.precision,(3894-false)/3894)
distance=pd.read_csv(OUT/"test_distance.csv")
assert np.array_equal(distance.groupby("model").n.sum().sort_index().to_numpy(),np.repeat(993,len(table)))
for row in table.itertuples():
    assert distance.loc[distance.model==row.model,"hit"].sum()==row.hits
print(f"Verified {len(table)} test models, 59 daily budgets each, 993 onsets, all APs and continuous errors.")

derived=ROOT/"数据/causal_hourly.npz"
if derived.exists() and (OUT/"causal_comparison.csv").is_file():
    meta=json.loads((OUT/"causal_source.json").read_text(encoding="utf-8"))
    if "derived_sha256" in meta:
        assert hashlib.sha256(derived.read_bytes()).hexdigest()==meta["derived_sha256"]
    with np.load(derived) as archive:
        rates=pd.DataFrame(archive["busy"],index=occ.index,columns=archive["zones"]).div(cap,axis="columns")
    selected=rates.rolling(169,min_periods=169).count().eq(169).loc["2023":]
    raw_onset=rates.ge(.8) & rates.shift().lt(.8)
    n_onset=int((raw_onset.loc[selected.index]&selected).to_numpy().sum())
    n_eligible=int(selected.to_numpy().sum())
    valid_per_day=selected.sum(axis=1).groupby(selected.index.date).sum()
    budget=int((valid_per_day//100).sum())
    cov=pd.read_csv(OUT/"causal_coverage.csv").set_index("split").loc["test"]
    assert int(cov.eligible)==n_eligible and int(cov.onsets)==n_onset
    scores=pd.read_csv(OUT/"causal_comparison.csv")
    assert set(scores.source)=={"published","past_only","frozen_on_past"}
    assert (scores.n==n_eligible).all() and (scores.alerts==budget).all()
    assert (scores.loc[scores.source!="published","onsets"]==n_onset).all()
    print(f"Verified the raw study cohort, {n_eligible} rows, {n_onset} raw onsets, and {budget} warnings.")


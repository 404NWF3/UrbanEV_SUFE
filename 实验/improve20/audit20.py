"""Independent cohort, tie-safe ranking, and uncertainty calculations for UrbanEV.

The audit uses the two public CSV files directly. No production data/model/metric
functions are imported. The rank at a tied cutoff is the first target hour and
then the smallest numeric zone ID.
"""
import argparse
import hashlib
from dataclasses import dataclass
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "结果" / "improve20"
SPLITS = {
    "val": ("2022-12-01", "2022-12-31 23:00", 204600, 4007, 1060),
    "test": ("2023-01-01", "2023-02-28 23:00", 389400, 6456, 993),
}


@dataclass(frozen=True)
class Cohort:
    rate: np.ndarray
    high: np.ndarray
    previous: np.ndarray
    dates: pd.DatetimeIndex
    nz: int

    @property
    def onset(self):
        return self.high & ~self.previous


@lru_cache(maxsize=2)
def cohort(split):
    start, end, total, n_high, n_onsets = SPLITS[split]
    occ = pd.read_csv(PROJECT/"数据"/"occupancy.csv", index_col=0, parse_dates=True)
    info = pd.read_csv(PROJECT/"数据"/"inf.csv")
    assert occ.index.equals(pd.date_range("2022-09-01", "2023-02-28 23:00", freq="h"))
    occ.columns = occ.columns.astype(int)
    occ = occ.sort_index(axis=1)
    capacity = info.groupby("TAZID").charge_count.sum()
    assert info.station_id.is_unique and set(capacity.index)==set(occ.columns)
    ratio = occ.div(capacity.loc[occ.columns], axis="columns")
    # Threshold in float64 prior to flattening so values exactly at 80% are high.
    flags = ratio.ge(.8)
    sl = slice(start,end)
    rates = ratio.loc[sl].to_numpy().ravel()
    high = flags.loc[sl].to_numpy().ravel()
    previous = flags.shift(1).loc[sl].to_numpy(dtype=bool).ravel()
    dates = ratio.loc[sl].index[::24]
    assert (len(rates), high.sum(), (high & ~previous).sum()) == (total,n_high,n_onsets)
    assert len(occ.columns)==275 and len(dates)*24*275==total
    return Cohort(rates,high,previous,dates,len(occ.columns))


def group_ap(y, score):
    """Sum the right-end precision times the recall increment at each distinct score."""
    positives = int(y.sum())
    if not positives:
        return float("nan")
    order = np.argsort(score, kind="stable")[::-1]
    thresholds = score[order]
    group_ends = np.r_[np.flatnonzero(thresholds[:-1]!=thresholds[1:]), len(y)-1]
    tp = np.cumsum(y[order],dtype=np.int64)[group_ends]
    n_new = np.diff(np.r_[0,tp])
    return float((n_new*(tp/(group_ends+1))).sum() / positives)


def top_mask(rows, k):
    """Row-wise top k using a kth order statistic and first-seen tie allocation."""
    cutoff = np.partition(rows,rows.shape[1]-k,axis=1)[:, -k, None]
    greater, tied = rows>cutoff, rows==cutoff
    n_ties = (k-greater.sum(axis=1))[:,None]
    result = greater | (tied & (tied.cumsum(axis=1)<=n_ties))
    assert np.all(result.sum(1)==k)
    return result


def select(scores, nz, hourly):
    if not hourly:
        return top_mask(scores.reshape(-1,24*nz),66).ravel()
    values = scores.reshape(-1,nz)
    take_two = np.arange(len(values)) % 4 == 0
    mask = np.zeros_like(values,dtype=bool)
    mask[take_two] = top_mask(values[take_two],2)
    mask[~take_two] = top_mask(values[~take_two],3)
    assert np.all(mask.reshape(-1,24*nz).sum(axis=1)==66)
    return mask.ravel()


def audit(scores, continuous=None, *, split="test", month=None, hourly=False):
    """Return a metric dictionary and per-day counts; score is in numeric zone order.

    If a regression vector is supplied, MAE/RMSE are measured on raw unavailable
    ratios. Classification scores alone have no continuous error.
    """
    c = cohort(split)
    scores = np.asarray(scores)
    assert scores.shape==c.rate.shape and np.isfinite(scores).all()
    if continuous is not None:
        continuous = np.asarray(continuous)
        assert continuous.shape==c.rate.shape and np.isfinite(continuous).all()
    keep = np.ones(len(c.dates),dtype=bool) if month is None else c.dates.month==month
    if not np.any(keep):
        raise ValueError(f"No complete days in {split} for month={month}")
    use = np.repeat(keep,24*c.nz)
    y, prev, score = c.high[use], c.previous[use], scores[use]
    new = y & ~prev
    alarm = select(score,c.nz,hourly)
    width = 24*c.nz
    days = pd.DataFrame({
        "date": c.dates[keep].strftime("%Y-%m-%d"),
        "onsets": new.reshape(-1,width).sum(axis=1),
        "alerts": alarm.reshape(-1,width).sum(axis=1),
        "hits": (new & alarm).reshape(-1,width).sum(axis=1),
        "fp": (~y & alarm).reshape(-1,width).sum(axis=1),
    })
    k, hits, fp, onsets = map(int,days[["alerts","hits","fp","onsets"]].sum())
    tp = k-fp
    m = dict(alerts=k, tp=tp, fp=fp, hits=hits, onsets=onsets,
             precision=tp/k, recall=tp/int(y.sum()), onset_recall=hits/onsets,
             ap=group_ap(y,score), onset_ap=group_ap(y[~prev],score[~prev]),
             fp_zone_day=fp/(len(days)*c.nz))
    if continuous is not None:
        error = continuous[use].astype(np.float64)-c.rate[use]
        m.update(mae=np.abs(error).mean().item(), rmse=np.sqrt(np.mean(error**2)).item())
    return m, days


def paired(lhs, rhs, repeats=5000, seed=2408):
    """Paired daily or circular seven-day bootstrap. Resample the shared denominator."""
    for column in ("date","onsets","alerts"):
        assert np.array_equal(lhs[column],rhs[column])
    n = len(lhs)
    new = lhs.onsets.to_numpy()
    diff_hits = lhs.hits.to_numpy() - rhs.hits.to_numpy()
    diff_tp = rhs.fp.to_numpy() - lhs.fp.to_numpy()
    alerts = lhs.alerts.to_numpy()
    rng = np.random.default_rng(seed)
    records = []
    for block in (1,7):
        starts = rng.integers(n,size=(repeats,(n+block-1)//block))
        indices = ((starts[:,:,None]+np.arange(block))%n).reshape(repeats,-1)[:,:n]
        for metric, numer, denom in (("onset_recall",diff_hits,new),("precision",diff_tp,alerts)):
            resampled = 100 * numer[indices].sum(axis=1) / denom[indices].sum(axis=1)
            lo,hi = np.quantile(resampled,[.025,.975])
            records.append(dict(metric=metric,block=block,replicates=repeats,
                                delta_pp=100*numer.sum()/denom.sum(),lo=lo,hi=hi))
    return records


POINT_MODELS={"D17","D18","D19","D20","R17-top1"}
REQUIRED = {"hits","onsets","precision","onset_recall","fp","ap","onset_ap"}


def check_reported(verified, reported, label):
    required = REQUIRED | ({"mae","rmse"} if "rmse" in verified else set())
    missing = {key for key in required if key not in reported or pd.isna(reported[key])}
    if missing:
        raise ValueError(f"{label} lacks {sorted(missing)}")
    for key in sorted(set(verified) & set(reported)):
        observed = reported[key]
        if not np.isclose(verified[key],observed,rtol=1e-9,atol=1e-10):
            raise ValueError(f"{label} {key}: independent {verified[key]}, reported {observed}")


def midcdf(reference, x):
    """Count all strictly smaller values and half of those equal, including new test scores."""
    values, counts = np.unique(reference,return_counts=True)
    ends = np.r_[0,counts.cumsum()]
    at = np.searchsorted(values,x)
    below = ends[at]
    safe = np.minimum(at,len(values)-1)
    ties = np.where((at < len(values)) & (values[safe]==x),counts[safe],0)
    return ((below + .5 * ties) / len(reference)).astype(np.float32)


def load_score(root,split,model,seed="ensemble"):
    return np.load(root/"scores"/split/f"{model}_{seed}.npy",allow_pickle=False,mmap_mode="r")


def neural_scores(root,split,model,seed,gate):
    raw = load_score(root,split,model,seed)
    return np.where(cohort(split).previous,-1e20,raw) if gate else raw


def reconstructed_fusion(root,split,spec,seed):
    neural,tree,alpha = spec["neural"],spec["tree"],spec["alpha"]
    if not 0 <= alpha <= 1:
        raise ValueError(f"Invalid neural weight {alpha}")
    if alpha==0:
        return load_score(root,split,tree)
    gate = spec["gate_neural"]
    a = neural_scores(root,split,neural,seed,gate)
    if alpha==1:
        return a
    ns = midcdf(neural_scores(root,"val",neural,seed,gate),a)
    ts = midcdf(load_score(root,"val",tree),load_score(root,split,tree))
    return (alpha*ns + (1-alpha)*ts).astype(np.float32)


def archived_c17():
    table = pd.read_csv(PROJECT/"结果"/"test_day.csv")
    days = table.loc[table.model=="C_17",["date","hits","onsets","false"]].rename(columns={"false":"fp"})
    days["alerts"] = 66
    assert days.hits.sum()==307 and days.onsets.sum()==993 and days.fp.sum()==1292
    return days.sort_values("date").reset_index(drop=True)


def validate_coverage(table):
    if table[["split","model","seed"]].duplicated().any():
        raise ValueError("Duplicate reported score series")
    all_keys = set(table[["split","model","seed"]].itertuples(index=False,name=None))
    expected = set()
    for split in ("val","test"):
        for i in range(1,21):
            for seed in ("17","29","43","ensemble"):
                expected.add((split,f"D{i:02d}",seed))
        for seed in ("17","29","43","ensemble"):
            expected.add((split,"R17-top1",seed))
        for model in ("D00","D00-gate","GB-H","GB-H-gate","GB-E","GB-Eplus","D01-gate","D15-prec80"):
            expected.add((split,model,"ensemble"))
    if expected-all_keys:
        raise ValueError(f"Missing expected series: {sorted(expected-all_keys)}")
    if {x[1:] for x in all_keys if x[0]=="test"}!={x[1:] for x in all_keys if x[0]=="val"}:
        raise ValueError("Different validation and test coverage")


def validate_gate(root,split,model,baseline):
    gate = load_score(root,split,model)
    raw = load_score(root,split,baseline)
    previous = cohort(split).previous
    assert gate[previous].max() <= gate[~previous].min()
    assert not (select(gate,275,False) & previous).any()
    order = np.argsort(raw[~previous],kind="stable")
    assert np.all(np.diff(gate[~previous][order])>=0)


def same_scores(ref, actual, label):
    if not np.array_equal(ref,actual):
        raise ValueError(f"Different scores for {label}, max error={np.max(abs(ref-actual))}")


def validation_quality(item):
    return item["hits"],item["onset_ap"],item["precision"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_fit_lock(root, lock):
    assert sha(Path(__file__).with_name("protocol.json"))==lock["protocol_sha256"]
    expected_keys = {f"d{i:02d}_{seed}"+("_refined" if lock["refined"].get(str(i),False) else "")
                     for i in [*range(15),*range(16,21),22] for seed in (17,29,43)}
    for key,name in (("fit_hashes","fit.json"),("weight_hashes","model.pt"),("validation_hashes","val.npy")):
        assert set(lock[key])==expected_keys
        for k,digest in lock[key].items():
            path=root/"runs"/k/name
            # The result bundle can carry only score archives. The val score
            # copy remains sufficient to independently check this locked series.
            if name=="val.npy" and not path.is_file():
                direction,seed,*_ = k.split("_")
                path=root/"scores"/"val"/f"{'R17-top1' if direction=='d22' else direction.upper()}_{seed}.npy"
            if path.is_file():
                assert sha(path)==digest, f"{k}: changed {name}"
            if name=="fit.json" and path.is_file():
                info=json.loads(path.read_text())
                trace=info["trace"]
                assert len(trace)==(20 if k.endswith("_refined") else 8)
                assert info.get("refine",False)==k.endswith("_refined")
                assert info["n_train"]==554400
                if info["direction"]>=17:
                    epoch=min(trace,key=lambda e:e["rmse"])
                else:
                    epoch=max(trace,key=validation_quality)
                assert info["epoch"]==epoch["epoch"]
    return len(expected_keys)


def check_selection(root,lock,verified):
    # First choose the neural input of the fusion on validation alone.
    neural = [f"D{i:02d}" for i in [*range(15),*range(16,21)]] + ["R17-top1"]
    screening = []
    for gate in (False,True):
        for model in neural:
            if gate:
                score = neural_scores(root,"val",model,"ensemble",True)
                m,_ = audit(score,split="val")
            else:
                m = verified[model]
            screening.append(dict(neural=model,gate_neural=gate,**m))
    best = max(screening,key=validation_quality)
    best_neural = best["neural"]
    use_gate = best["gate_neural"]
    for key in ("neural","gate_neural"):
        assert best[key]==lock["fusion"][key]==lock["precision80"][key]
    a = neural_scores(root,"val",best_neural,"ensemble",use_gate)
    na = midcdf(a,a)
    grid = []
    for tree in ("GB-H","GB-H-gate","GB-E","GB-Eplus"):
        b = load_score(root,"val",tree)
        nb = midcdf(b,b)
        for step in range(11):
            alpha = step/10
            if step==0:
                scores=b
            elif step==10:
                scores=a
            else:
                scores=(alpha*na+(1-alpha)*nb).astype(np.float32)
            met,_=audit(scores,split="val")
            grid.append(dict(neural=best_neural,gate_neural=use_gate,tree=tree,alpha=alpha,**met))
    for spec,records in (("fusion",grid),("precision80",[r for r in grid if r["precision"]>=.8])):
        best = max(records,key=validation_quality)
        for key in ("neural","gate_neural","tree","alpha"):
            assert best[key]==lock[spec][key], f"{spec}: {key}"
        for key in REQUIRED:
            assert np.isclose(best[key],lock[spec][key],rtol=1e-9,atol=1e-10), f"{spec}: {key}"
    candidates = list(lock["validation"])
    winner=max(candidates,key=lambda k:validation_quality(verified[k]))
    assert winner==lock["winner"], f"Independent validation winner {winner} vs {lock['winner']}"
    for name,reported in lock["validation"].items():
        for key in ("hits","onset_ap","precision"):
            assert np.isclose(verified[name][key],reported[key],rtol=1e-9,atol=1e-10)
    return len(grid)


def budget_summary(root):
    """Count each terminal Slurm array element, including unsuccessful GPU time."""
    book = json.loads((root/"submissions.json").read_text())
    ledger = pd.read_csv(root/"gpu_ledger.csv")
    listed = set()
    for batch in book:
        indices = []
        for item in batch["indices"].split(","):
            endpoints = list(map(int,item.split("-")))
            indices.extend(range(endpoints[0],endpoints[-1]+1))
        assert len(set(indices))==batch["elements"]
        listed.update(f"{batch['id']}_{i}" for i in indices)
    assert set(ledger.job)==listed and not ledger.job.duplicated().any()
    assert ledger.state.str.split().str[0].isin(["COMPLETED","FAILED","TIMEOUT","CANCELLED","OUT_OF_MEMORY","NODE_FAIL",
                              "PREEMPTED","DEADLINE","BOOT_FAIL"]).all()
    for r in ledger.itertuples():
        if r.gpu_seconds>0:
            assert "gres/gpu=1" in r.resources.split(","), f"Unexpected GPU count for {r.job}"
    total=int(ledger.gpu_seconds.sum())
    assert total<=72000, f"GPU budget exceeded: {total} seconds"
    return dict(seconds=total, hours=total/3600, terminal_jobs=len(ledger),
                by_stage=ledger.groupby("stage").gpu_seconds.sum().to_dict(),
                by_state=ledger.groupby("state").gpu_seconds.sum().to_dict())


def check(root):
    lock = json.loads((root/"selection.json").read_text())
    table = pd.read_csv(root/"metrics.csv",dtype={"seed":str})
    validate_coverage(table)
    locked_replicas=check_fit_lock(root,lock)
    summaries, uncertainty, alternate = [], [], []
    for split in ("val","test"):
        by_day, checked = {}, {}
        split_rows = table[table.split==split]
        for row in split_rows.itertuples(index=False):
            model,seed = row.model,row.seed
            scores = load_score(root,split,model,seed)
            is_point = model in POINT_MODELS
            if not is_point and ("rmse" in table and pd.notna(getattr(row,"rmse",np.nan))):
                raise ValueError(f"Unexpected continuous error for {model}")
            m,days = audit(scores,scores if is_point else None,split=split)
            check_reported(m,row._asdict(),(split,model,seed))
            if seed=="ensemble":
                by_day[model]=days
                checked[model]=m
            if model=="D15" or model=="D15-prec80":
                which = "fusion" if model=="D15" else "precision80"
                same_scores(reconstructed_fusion(root,split,lock[which],seed),scores,(split,model,seed))
            elif (model=="R17-top1" or model.startswith("D") and model[1:].isdigit()) and seed=="ensemble":
                seeds = split_rows.loc[split_rows.model==model,"seed"]
                if {"17","29","43"}.issubset(seeds):
                    people = [load_score(root,split,model,s) for s in ("17","29","43")]
                    same_scores(np.mean(people,axis=0),scores,(split,model,seed))
        if split=="val":
            check_selection(root,lock,checked)
        validate_gate(root,split,"GB-H-gate","GB-H")
        validate_gate(root,split,"D00-gate","D00")
        validate_gate(root,split,"D01-gate","D01")
        summaries.append(dict(split=split,series=len(split_rows),days=len(cohort(split).dates),
                              candidates=len(cohort(split).rate)))

        winner = lock["winner"]
        if split=="test":
            by_day["historical-C17"] = archived_c17()
            for against in ("historical-C17","GB-H-gate","GB-Eplus","D00-gate","D01","D01-gate"):
                for item in paired(by_day[winner],by_day[against]):
                    uncertainty.append(dict(winner=winner,against=against,**item))
            for model in dict.fromkeys([winner,"D01","D00-gate","D01-gate","GB-H-gate","GB-Eplus"]):
                score = load_score(root,split,model)
                point = score if model in POINT_MODELS else None
                for month,hourly in ((1,False),(2,False),(None,True)):
                    m,_ = audit(score,point,split=split,month=month,hourly=hourly)
                    alternate.append(dict(model=model,month=month,policy="hourly" if hourly else "daily",**m))
    pd.DataFrame(uncertainty).to_csv(root/"audit_paired.csv",index=False)
    pd.DataFrame(alternate).to_csv(root/"audit_month_hourly.csv",index=False)
    (root/"audit20.json").write_text(json.dumps({"coverage":summaries,"winner":lock["winner"],
            "aggregation":"each reported series independently ranked from raw CSV labels",
            "locked_replicas":locked_replicas,"validation_neural_inputs":42,"validation_fusion_grid":44,"gpu":budget_summary(root),
            "bootstrap_replicates":5000,"bootstrap_seed":2408},indent=2)+"\n")
    return summaries


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=RESULTS)
    print(check(parser.parse_args().results))

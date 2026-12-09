"""Rebuild external univariate TimeRecipe descriptor profiles using the public TFB definitions.

Input snapshots from THUML/Time-Series-Library (2b66e59...), Davidham3/pems-stsgcn
(c4a988c...) and UrbanEV. Only hourly rows preceding December enter the UrbanEV profile.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pycatch22
from scipy.signal import argrelextrema
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import OUT, Panel

PROFILE = ["Transition", "Shifting", "Seasonality", "Trend", "Stationarity"]
STANDARD = ("etth1", "etth2", "ettm1", "ettm2", "ili", "ecl", "exchange", "weather")
PEMS = ("PEMS03", "PEMS04", "PEMS07", "PEMS08")
M4_SIZES = {"Daily":4227, "Hourly":414, "Weekly":359, "Monthly":48000, "Quarterly":24000, "Yearly":23000}
PERIODS = (4, 7, 12, 24, 48, 52, 96, 144, 168, 336, 672, 1008, 1440)
CAP = 2184


def tfb_period(p):
    for k,r in ((4,1),(7,1),(12,2),(24,3),(48,1),(52,2),(96,10),(144,10),(168,10),
                (336,50),(672,20),(720,20),(1008,100),(1440,200),(8766,500),(10080,500),
                (21600,2000),(43200,2000)):
        if abs(p-k)<=r or k==48 and 44<=p<=48:
            return k
    return p


def measure(job):
    name, identifier, arr = job
    x = np.asarray(arr, dtype=float)[-CAP:]
    x = x[np.isfinite(x)]
    row = dict(dataset=name, series=identifier, n=len(x))
    if len(x)<10 or np.ptp(x)==0:
        return {**row, **dict.fromkeys(PROFILE, np.nan)}
    # TFB chooses the STL period giving the highest seasonal strength.
    amplitude = abs(np.fft.fft(x))[:len(x)//2]
    peaks = argrelextrema(amplitude, np.greater)[0]
    by_power = peaks[np.argsort(-amplitude[peaks], kind="stable")]
    picked = []
    for frequency in by_power:
        p = tfb_period(round(len(x)/frequency))
        if p>=4 and p not in picked:
            picked.append(p)
        if len(picked)==3:
            break
    best = (-float("inf"), 0.)
    for period in dict.fromkeys([*picked,*PERIODS]):
        if period >= max(len(x)//3,12):
            continue
        fit = STL(x, period=int(period)).fit()
        resid = np.var(fit.resid)
        def strength(part):
            total = np.var(part + fit.resid)
            return max(0.,1-resid/total) if total>0 else 0.
        pair = strength(fit.seasonal), strength(fit.trend)
        if pair[0]>=best[0]:
            best = pair
    row.update(Transition=pycatch22.SB_TransitionMatrix_3ac_sumdiagcov(x.tolist()),
               Shifting=abs(pycatch22.DN_OutlierInclude_p_001_mdrmd(x.tolist())),
               Seasonality=best[0], Trend=best[1], Stationarity=adfuller(x, autolag="AIC")[1])
    return row


def external_series(folder):
    for ds in STANDARD:
        path = folder / (ds+".csv")
        values = pd.read_csv(path, encoding="latin1",usecols=["OT"])["OT"].to_numpy()
        yield ds,"OT",values[-CAP:]
    import pyarrow.parquet as pq
    for ds in PEMS:
        table = pq.read_table(folder/(ds+".parquet"),columns=["flow"])
        values = np.stack(table["flow"].slice(len(table)-CAP).to_numpy())[:,-1]
        yield ds,"last sensor flow",values
    for freq,total in M4_SIZES.items():
        selected = set(np.random.default_rng(1248).choice(total,min(total,64),replace=False))
        with (folder/("M4"+freq+".csv")).open() as handle:
            lines=csv.reader(handle)
            next(lines)
            for i,line in enumerate(lines):
                if i in selected:
                    yield "M4"+freq,line[0],np.asarray([v for v in line[1:] if v],dtype=float)[-CAP:]
            if i+1!=total:
                raise ValueError(f"Unexpected number of M4 {freq} series: {i+1}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external_folder",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--out",type=Path,default=OUT/"improve20"/"recipe")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    panel=Panel()
    train_end=panel.bounds["train"][1]
    assert train_end==CAP
    jobs=[("UrbanEV",str(z),panel.r[:train_end,i]) for i,z in enumerate(panel.zones)]
    jobs.extend(external_series(args.external_folder))
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(measure,jobs,chunksize=2))
    by_series=pd.DataFrame(rows)
    by_series.to_csv(args.out/"profile_series.csv",index=False)
    by_series.groupby("dataset")[PROFILE].mean().to_csv(args.out/"profiles.csv")
    print(by_series.groupby("dataset")[PROFILE].count().to_string(),flush=True)


if __name__=="__main__":
    main()

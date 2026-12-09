"""Reserve aggregate GPU time before submitting to the designated Slurm queue."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/"结果"/"improve20"
OUT.mkdir(parents=True,exist_ok=True)
BOOK=OUT/"submissions.json"
REMOTE="urbanev-goal20-20261208"
LIMIT=20*3600
TERMINAL={"COMPLETED","FAILED","CANCELLED","OUT_OF_MEMORY","TIMEOUT","PREEMPTED","NODE_FAIL","BOOT_FAIL","DEADLINE"}


def ssh(command):
    return subprocess.check_output(["ssh","-o","BatchMode=yes","hpcmaster",command],text=True).strip()


def expand(spec):
    result=set()
    for token in spec.split(","):
        v=[int(x) for x in token.split("-")]
        if min(v)<0 or len(v)>2 or v[-1]<v[0]:
            raise ValueError(spec)
        result.update(range(v[0],v[-1]+1))
    return sorted(result)


def ledger(jobs):
    ids=",".join(j["id"] for j in jobs)
    lines=ssh(f"sacct -X -n -P -j {ids} -o JobID,State,ElapsedRaw,AllocTRES,ExitCode").splitlines() if ids else []
    rows={v[0]:v[1:] for v in (line.split("|") for line in lines) if len(v)==5}
    used=reserved=0
    records=[]
    for j in jobs:
        for i in expand(j["indices"]):
            key=f"{j['id']}_{i}"
            state,elapsed,res,exit_code=rows.get(key,("PENDING_OR_UNREPORTED","0","",""))
            seconds=int(elapsed) if re.search(r"gres/gpu(?:[:=])",res) else 0
            used+=seconds
            if state.split()[0] not in TERMINAL:
                reserved+=max(0,j["minutes"]*60-seconds)
            records.append([key,j["stage"],i,state,seconds,j["minutes"],exit_code,res])
    with (OUT/"gpu_ledger.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["job","stage","index","state","gpu_seconds","limit_minutes","exit_code","resources"]);writer.writerows(records)
    return used,reserved


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["status","fit","refit","test"])
    ap.add_argument("--indices");ap.add_argument("--minutes",type=int)
    args=ap.parse_args()
    jobs=json.loads(BOOK.read_text())
    used,reserved=ledger(jobs)
    print(f"used_gpu_seconds={used} unspent_reserved_seconds={reserved} available={LIMIT-used-reserved}",flush=True)
    if args.stage!="status":
        if not args.indices or not re.fullmatch("[0-9,-]+",args.indices) or not args.minutes or args.minutes<1:
            ap.error("submission requires array indices and positive minutes")
        n=len(expand(args.indices))
        if used+reserved+n*args.minutes*60>LIMIT:
            raise SystemExit("GPU reservation exceeds cumulative 20-hour budget")
        jid=ssh(f"cd {REMOTE} && sbatch --parsable --time={args.minutes} --array={args.indices}%4 实验/improve20/job.sh {args.stage}")
        if not jid.isdecimal():
            raise ValueError(jid)
        jobs.append(dict(id=jid,stage=args.stage,indices=args.indices,elements=n,minutes=args.minutes))
        BOOK.write_text(json.dumps(jobs,indent=2)+"\n")
        print(jid)

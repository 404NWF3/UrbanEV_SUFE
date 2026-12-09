"""Recreate the project's model metrics, figures and LaTeX rows."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

scripts=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--archive",type=Path,help="Optional original UrbanEV station ZIP used to rebuild the hourly panel")
args=parser.parse_args()
env=os.environ.copy()
env.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
env.setdefault("PYTHONIOENCODING","utf-8")
steps=[("explore.py",),("tabular.py","fit"),("deep.py","fit"),("tabular.py","test"),
       ("deep.py","test"),("evaluate.py",)]
raw=("causal.py","--archive",str(args.archive.resolve())) if args.archive else ("causal.py",)
for script,*arguments in [*steps,raw,("verify.py",),("tables.py",),("figures.py",)]:
    subprocess.run([sys.executable,"-u",str(scripts/script),*arguments],env=env,check=True)


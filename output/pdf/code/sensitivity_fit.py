"""Run with Python 3.12 and 实验/requirements.txt. Argument: separate work directory."""
import sys, subprocess, runpy, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'实验'
sys.path.insert(0,str(EXP))

def fit(job):
    tau,seed,kind=job
    folder=Path(sys.argv[1]).resolve()/str(tau)
    folder.mkdir(exist_ok=True,parents=True)
    if kind=='net':
        script='neural_head/train_head.py'
        args='--variant custom --time 1 --prior 1 --aux-onset --name lwep2_ao --prior-version v2 --listwise-weight 0.2 --ext-head --threads 2'.split()
    else:
        script='tree_exp/train_tree_exp.py'
        args=f'--split dec --target high --name high{seed} --groups base,price,vol_dur2 --trees 300 --leaves 63 --lr 0.05 --threads 2 --gating'.split()
    with (folder/f'{kind}{seed}.log').open('w') as log:
        subprocess.run([sys.executable,__file__,str(folder),'worker',str(tau),str(EXP/script),'--output-dir',str(folder),'--seed',str(seed),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    print('done',job,flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='worker':
        import data
        # Change the one threshold before constructing Panel, priors and targets.
        data.TAU=float(sys.argv[3])/100
        sys.argv=sys.argv[4:]
        runpy.run_path(sys.argv[0],run_name='__main__')
    else:
        jobs=[(tau,seed,k) for k in ('net','tree') for seed in (17,29,43) for tau in (70,90)]
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(fit,jobs))

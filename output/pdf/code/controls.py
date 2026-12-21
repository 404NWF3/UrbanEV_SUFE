"""Optional CPU refits for the single-month calibration and matched sampling controls."""
from pathlib import Path
import sys, os, subprocess
ROOT=Path(__file__).resolve().parents[3]
CACHE=ROOT/'tmp/pdfs/refits'
CACHE.mkdir(parents=True,exist_ok=True)
script=ROOT/'实验/neural_head/train_head.py'
# Use a separate output directory. Leave the published trainer and its results intact.
src=script.read_text().replace('OUT = ROOT / "结果" / "neural_head"', 'OUT = Path(__import__("os").environ["REFIT_DIR"])')
assert 'if args.listwise_weight > 0:' in src
for setting,split,mode in [('ltp_ao','rolling','point'),('matched','dec','matched'),('ltp_ao','dec','point')]:
    for seed in (17,29,43):
        key=setting+'_'+str(seed)+('_nov' if split=='rolling' else '')
        if (CACHE/f'runs/{key}_head_prior_val.npy').exists(): continue
        # Grouped sampling is retained even at zero coefficient, all other code is identical.
        code=src if mode=='point' else src.replace('if args.listwise_weight > 0:', 'if args.listwise_weight >= 0:')
        cmd=[sys.executable,'-c',f'__file__={str(script)!r}\n'+code,'--variant','custom','--time','1','--prior','1','--name',setting,'--aux-onset','--seed',str(seed),'--split',split,'--threads','8']
        subprocess.run(cmd,check=True,cwd=ROOT,env=dict(os.environ,REFIT_DIR=str(CACHE)))

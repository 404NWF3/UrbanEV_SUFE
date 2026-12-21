"""One fixed seed, entirely within the September–November development period."""
import sys, os, json, subprocess, csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CACHE=ROOT/'tmp/pdfs/refits'
CACHE.mkdir(parents=True,exist_ok=True)
script=ROOT/'实验/neural_head/train_head.py'
src=script.read_text().replace('OUT = ROOT / "结果" / "neural_head"', 'OUT = Path(__import__("os").environ["REFIT_DIR"])')
assert 'REFIT_DIR' in src
archive={
'ltp_ao':'',
'ltp_s2_ao':'--neigh 1 --neigh-version v2',
'sys_ao':'--sys-head',
'boost3_ao':'--abrupt-boost 3',
'boost6_ao':'--abrupt-boost 6',
'day1_ao':'--day-batch',
'dayh3_ao':'--day-batch --hard-k 66 --hard-weight 3',
'tab_ao':'--tab-head',
'p2_ao':'--prior-version v2',
'p4_ao':'--prior-version v4',
}
cases={
'lw02_p2':'--listwise-weight 0.2 --prior-version v2',
'lwc_ao':'--listwise-weight 0.2 --prior-version v2 --conv-head',
'lg_ao':'--listwise-weight 0.2 --gru-head',
}
if '--point' in sys.argv: cases=archive
rows=[]
for name,flags in cases.items():
    path=CACHE/'runs'/f'{name}_17_nov.json'
    if not path.exists():
        cmd=[sys.executable,'-c',f'__file__={str(script)!r}\n'+src,'--variant','custom','--time','1','--prior','1','--name',name,'--aux-onset','--seed','17','--split','rolling','--threads','8']+flags.split()
        subprocess.run(cmd,check=True,cwd=ROOT,env=dict(os.environ,REFIT_DIR=str(CACHE)))
    data=json.loads(path.read_text())
    assert (data['n_train'],data['n_val'])==(356400,198000)
    rows.append(dict(model=name,seed=17,flags=flags,epoch=data['best_epoch'],**data['selected']))
    print(rows[-1],flush=True)
output='november_point.csv' if '--point' in sys.argv else 'november_refit.csv'
with open(ROOT/'output/pdf/evidence'/output,'w') as file:
    w=csv.DictWriter(file,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

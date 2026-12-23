"""Compute both models' predictions in separate workers, then fuse per December CDF."""
import sys,subprocess
from pathlib import Path
import numpy as np
from sensitivity_fit import EXP, ROOT
import data
from tree_exp.final_fusion import contributions

def predict(work,tau,kind):
    data.TAU=tau/100
    p=data.Panel()
    assert np.array_equal(p.state,p.r>=tau/100)
    folder=ROOT/'结果/ADR024/lag' if tau==80 else work/str(tau)
    if kind=='tree':
        import lightgbm as lgb
        from tree_exp.features_ext import ExtFeatures
        src=ExtFeatures(p)
        scores={}
        for split in ['val','test']:
            x,names=src.build(p.ids(split),{'base','price','vol_dur2'})
            assert len(names)==81
            seeds=[]
            for seed in data.SEEDS:
                model=lgb.Booster(model_file=str(folder/f'high{seed}_dec.lgb'))
                assert model.feature_name()==names
                seeds.append(model.predict(x,num_threads=1).astype(np.float32))
            scores[split]=np.mean(seeds,axis=0)
    else:
        import run,torch
        torch.set_num_threads(3)
        scores=run.neural(p,folder)
    np.savez(work/f'{kind}{tau}.npz',**scores)

if __name__=='__main__':
    work=Path(sys.argv[1]).resolve()
    if len(sys.argv)>3:
        predict(work,int(sys.argv[2]),sys.argv[3])
    else:
        for tau in [int(sys.argv[2])] if len(sys.argv)>2 else [80,70,90]:
            for kind in ['tree','net']:
                subprocess.run([sys.executable,__file__,str(work),str(tau),kind],check=True)
            data.TAU=tau/100
            p=data.Panel()
            prev=p.targets(p.ids('val'))[2]
            t,n=[np.load(work/f'{k}{tau}.npz') for k in ('tree','net')]
            refs=[np.where(prev,-1e20,s['val']) for s in (t,n)]
            fusion=sum(contributions(*refs,t['test'],n['test']))
            np.savez(work/f'scores{tau}.npz',fusion=fusion,tree=t['test'],net=n['test'])
            print(tau,'scored',flush=True)

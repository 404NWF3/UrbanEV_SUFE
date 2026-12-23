"""Test event composition at fixed scores and audit the fitting configuration."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sensitivity_fit import ROOT
from data import Panel,SEEDS
from metrics import alarm_list
work=Path(sys.argv[1])
out=ROOT/'output/pdf/evidence/sensitivity'
p=Panel()
t,z=np.divmod(p.ids('test'),p.nz)
records=[]; settings=[]
for tau in (70,80,90):
    folder=ROOT/'结果/ADR024/lag' if tau==80 else work/str(tau)
    for seed in SEEDS:
        meta=json.loads((folder/f'lwep2_ao_{seed}.json').read_text())
        tree=json.loads((folder/f'high{seed}_dec.json').read_text())
        assert meta['n_train']==tree['n_train']==554400 and tree['n_features']==81
        assert not meta['published_price'] and not tree['published_price']
        assert meta['epochs']==8 and meta['ext_fit']=='dec'
        assert tree['params']['n_estimators']==300
        best=max(meta['trace'],key=lambda d:(d['hits'],d['onset_ap'],d['precision']))
        assert best['epoch']==meta['best_epoch']
        settings.append(dict(tau=tau,seed=seed,epoch=best['epoch'],val_hits=best['hits'],val_ap=best['onset_ap']))
    m=np.load(work/f'scores{tau}.npz')
    prev=p.r[t-1,z]>=tau/100
    high=p.r[t,z]>=tau/100
    inc=high & ~prev
    for policy in ('day','hour'):
        for exclude in (False,True):
            mask=alarm_list(np.where(prev & exclude,-np.inf,m['tree']),p.nz,hourly=policy=='hour')
            h=[int((mask & (prev==i) & (high==j)).sum()) for i in (0,1) for j in (0,1)]
            assert sum(h)==3894 and (not exclude or h[2]+h[3]==0)
            records.append(dict(tau=tau,policy=policy,exclude=exclude,events=sum(inc),
                h00=h[0],h01=h[1],h10=h[2],h11=h[3],precision_high=100*(h[1]+h[3])/3894,
                recall_onset=100*h[1]/inc.sum()))
pd.DataFrame(records).to_csv(out/'transitions.csv',index=False)
pd.DataFrame(settings).to_csv(out/'selection.csv',index=False)
print(pd.DataFrame(records).round(2).to_string(index=False))

"""Build Appendix A from score files (sensitivity_score.py). No fitting on test."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sensitivity_fit import ROOT
from data import Panel
from metrics import alarm_list
work=Path(sys.argv[1])
base=ROOT/'output/pdf/evidence'
out=base/'sensitivity'
out.mkdir(exist_ok=True)
p=Panel()
ids=p.ids('test')
t,z=np.divmod(ids,p.nz)
assert len(ids)==59*6600 and p.nz==275
idx=((np.random.default_rng(2408).integers(0,59,(5000,9))[:,:,None]+np.arange(7))%59).reshape(5000,-1)[:,:59]
def day(x): return x.reshape(59,-1).sum(axis=1)
def interval(a,b):
    boot=100*a[idx].sum(1)/b[idx].sum(1)
    return np.quantile(boot,[.025,.975])
def ranks(x,columns):
    order=np.argsort(-x.reshape(-1,columns),axis=1,kind='stable')
    result=np.empty_like(order)
    np.put_along_axis(result,order,np.arange(columns)[None,:],axis=1)
    return result.ravel()
rows=[]; dates=[]; paired=[]; daily={}
models={80:np.load(work/'scores80.npz')}
for tau in (70,90):models[tau]=np.load(work/f'scores{tau}.npz')
for tau in (70,80,90):
    eligible=p.r[t-1,z]<tau/100
    event=eligible & (p.r[t,z]>=tau/100)
    counts=day(event)
    assert counts.sum()=={70:1720,80:993,90:556}[tau]
    scenarios=[('direct',models[80]['fusion'])]
    scenarios.extend([('matched',models[tau]['fusion']),('tree',models[tau]['tree']),('net',models[tau]['net'])])
    for name,scores in scenarios:
        assert np.isfinite(scores).all()
        scored=np.where(eligible,scores,-np.inf)
        ap=average_precision_score(event[eligible],scores[eligible])
        for policy,size in [('day',6600),('hour',275)]:
            rank=ranks(scored,size)
            for k in range(33,331,33):
                quota=np.diff(np.arange(25)*k//24)
                selected=(rank<k) if policy=='day' else (rank<quota[t%24])
                assert not (selected & ~eligible).any() and (day(selected)==k).all()
                if k==66: assert np.array_equal(selected,alarm_list(scored,p.nz,hourly=policy=='hour'))
                h=day(event & selected)
                daily[name,policy,k]=h
                top=np.minimum(counts,k).sum() if policy=='day' else np.minimum(event.reshape(59,24,275).sum(2),quota).sum()
                assert h.sum()<=top
                lo,hi=interval(h,counts)
                rows.append(dict(tau=tau,model=name,policy=policy,K=k,events=counts.sum(),alerts=59*k,hits=h.sum(),
                    fp=59*k-h.sum(),miss=counts.sum()-h.sum(),ceiling=top,recall=100*h.sum()/counts.sum(),
                    lo=lo,hi=hi,precision=100*h.sum()/(59*k),ap=ap))
                for dt,n,hit in zip(p.time[t[::6600]].date,counts,h):
                    dates.append((dt,tau,name,policy,k,n,hit))
    for k in range(33,331,33):
        for pol in ('day','hour'):
            for ref,pol2 in [('direct',pol),('tree',pol),('net',pol),('matched','hour')]:
                if ref=='matched' and pol=='hour': continue
                delta=daily['matched',pol,k]-daily[ref,pol2,k]
                lo,hi=interval(delta,counts)
                paired.append(dict(tau=tau,K=k,policy=pol,ref=ref,ref_policy=pol2,
                    hits_diff=delta.sum(),pp=100*delta.sum()/counts.sum(),lo=lo,hi=hi,jan=delta[:31].sum(),feb=delta[31:].sum()))
df=pd.DataFrame(rows)
for r in pd.read_csv(base/'fusion/policies.csv').itertuples():
    a=df.query("model=='direct' and policy=='day' and tau==@r.threshold*100 and K==@r.budget*6600").iloc[0]
    assert (a.hits,a.fp,a.events)==(r.hits,r.fp,r.events) and abs(a.ap-r.ap)<1e-6
raw=pd.DataFrame(dates,columns=['date','tau','model','policy','K','events','hits'])
known=pd.read_csv(base/'fusion/daily.csv')
for m,col in [('matched','fusion'),('tree','high'),('net','neural')]:
    for policy,suf in [('day',''),('hour','_hourly')]:
        a=raw.query('tau==80 and K==66 and model==@m and policy==@policy')
        assert np.array_equal(a.hits.values,known[col+suf].values),(m,policy,a.hits.sum(),known[col+suf].sum())
print('All published daily counts and all five original sensitivity rows verified.')
df.to_csv(out/'grid.csv',index=False)
raw.to_csv(out/'daily.csv',index=False)
pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
print(df.query("K in [66,132,330] and model=='matched'").round(3).to_string(index=False))

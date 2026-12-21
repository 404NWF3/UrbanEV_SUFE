"""Reproduce the paper's tables and checks using the retained checkpoints and predictions."""
import sys, os, json, io, hashlib, subprocess, copy, inspect, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from sklearn.metrics import average_precision_score as ap
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
OUT=BASE/'evidence'
OUT.mkdir(exist_ok=True)
R=ROOT/'结果'
B=R/'基准'
H=R/'neural_head'
D=H/'diagnostics'
A=ROOT/'tmp/pdfs'
sys.path.insert(0,str(ROOT/'实验'))
from data import Panel,SEEDS
from metrics import alarm_list,evaluate
from neural_head import train_head as tr, calibration_diag as calib
from neural_head.heads import MultiView
from neural_head.score_test import SPECS
from neural_head.final_ensemble_latest import rank
from improve20 import driver
from improve20.extensions import prior_features
from neural_head.spatial_diag import zone_centers,haversine,weight_matrix
from neural_head.last_batch_diag import station_graph,demean
torch.set_num_threads(4)
p=Panel()
val=p.ids('val')
test=p.ids('test')
nov=np.arange(p.time.get_loc('2022-11-01 00:00')*275,val[0])
def save(a,name,show=True):
    frame=pd.DataFrame(a)
    frame.to_csv(OUT/(name+'.csv'),index=False)
    if show: print(name,'\n',frame.round(5).to_string(index=False),flush=True)
    return frame
def stats(panel,ids,tau=.8):
    t,z=np.divmod(ids,p.nz)
    now=panel.r[t-1,z]
    y=panel.r[t,z]
    return now,y,now>=tau,(now<tau)&(y>=tau)
def sample():
    rows=[]
    for name,ids in [('Sep-Oct',p.ids('train')[:356400]),('Nov',nov),('Train',p.ids('train')),('Dec',val),('Jan-Feb',test)]:
        n,y,h,e=stats(p,ids)
        rows.append(dict(sample=name,n=len(y),n00=(~h&~e).sum(),n01=e.sum(),n10=(h&(y<.8)).sum(),n11=(h&(y>=.8)).sum(),
                         corr=np.corrcoef(n,y)[0,1],persistent=np.mean(y[h]>=.8)))
    save(rows,'splits')
    scores=pd.read_csv(B/'test_metrics.csv').set_index('model')
    gated=pd.read_csv(B/'normal_only_policy.csv').set_index('model').hits
    scores['gate']=gated
    fr=pd.read_csv(B/'frontier_test_metrics.csv')
    f=fr.groupby('model',sort=False).mean(numeric_only=True)
    keys=['persist','day','week','lrl2','rf','gb4']
    raw=scores.loc[keys]
    for letter in 'ABCD':
        raw.loc[letter]=scores.loc[[letter+'_'+str(s) for s in SEEDS]].mean()
    raw.loc['xPatch']=scores.loc['X_17']
    # Frozen predictions are in the project history. A saved row permits runs in a shallow checkout.
    if (OUT/'timer.csv').exists():
        tm=pd.read_csv(OUT/'timer.csv').iloc[0].to_dict()
    else:
        pred=np.load(io.BytesIO(subprocess.check_output(['git','show','858075f:结果/timer_zeroshot/test_predictions.npz'],cwd=ROOT)))['score']
        tm=evaluate(p,test,pred,pred)
        tm['gate']=evaluate(p,test,np.where(p.targets(test)[2],-1e20,pred))['hits']
        assert tm['hits']==46
        save([tm],'timer',False)
    raw=pd.concat([raw.iloc[:6],f,pd.DataFrame([tm],index=['Timer']),raw.iloc[6:]])
    save(raw[['rmse','ap','precision','fp','hits','onset_recall','onset_ap','gate']].rename_axis('model').reset_index(),'sample')
    tt=pd.read_csv(B/'test_transitions.csv')
    save(tt.loc[(tt.model=='A_17') & (tt.state=='onset')],'regression_onset',False)
    data=tt.pivot(index='model',columns='state',values='alerted').loc[keys+['A_17','B_17','C_17']]
    assert (data.sum(axis=1)==3894).all()
    save(data.reset_index(),'transitions')
    tune=pd.read_csv(B/'tuning/search_validation.csv')
    assert len(tune)==432
    save(pd.read_csv(B/'tuning/test_metrics_tuned.csv')[['model','version','hits','ap','onset_ap']],'tuning',False)
    curves=pd.read_csv(D/'val_miss_rank_buckets.csv').iloc[1:]
    assert list(curves.missed)==[175,198,69,74,76]
    save(curves,'rank',False)
    save(pd.read_csv(D/'val_hit_miss_summary.csv'),'errors',False)
@torch.inference_mode()
def views(panel,ids,kind,version,details=False,raw=False):
    src=tr.BatchSource(panel,'cpu',prior_version=version)
    if raw: src.prior=torch.tensor(masked_prior(panel,version))
    fit=MultiView(prior_dim=src.prior_dim,**{k:v for k,v in SPECS[kind].items() if k!='prior_version'}).eval()
    preds=[]; wts=[]; contrib=[]
    for seed in SEEDS:
        fit.load_state_dict(torch.load(R/'ADR019'/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True))
        buf=[]; parts=[]
        for sel in np.array_split(ids,int(np.ceil(len(ids)/8192))):
            x,tf,nf,pf,tabf,sysf,pr,lc,*_=src.batch(sel)
            s,lg,w=fit(x,tf,nf,pf,pr,lc,tabf,sysf)
            buf.append(s.numpy())
            if details: parts.append((torch.stack(list(lg.values()),1)*w).numpy())
        preds.append(np.concatenate(buf))
        if details:
            contrib.append(np.vstack(parts))
            wts.append(dict(seed=seed,**dict(zip(fit.names,w.tolist())),bias=fit.bias.item()))
    if details:
        c=np.mean(contrib,axis=0)
        wt=save(wts,'weights')
        assert np.allclose(c.sum(axis=1)+wt.bias.mean(),np.mean(preds,axis=0),atol=1e-5)
        corr=pd.DataFrame(c[~panel.targets(ids)[2]],columns=fit.names).corr('spearman')
        save(corr.rename_axis('branch').reset_index(),'spearman')
    return np.mean(preds,axis=0)
def masked_prior(panel,version):
    # Skip updates at unknown transitions, keeping wall-clock decay and recency.
    valid=np.isfinite(panel.r)
    ok=valid&np.roll(valid,1,axis=0)
    ok[0]=False
    fn=prior_features if version=='v1' else tr.causal_prior_v2
    code=inspect.getsource(fn).replace('risk = ~panel.state[j-1]','risk = ok[j] & ~panel.state[j-1]').replace('onset = state & ~prev_state','onset = state & ~prev_state & ok').replace('risk = ~prev_state','risk = ~prev_state & ok')
    assert 'ok' in code
    env={'np':np,'ok':ok}
    exec(code,env)
    return env[fn.__name__](panel)
@torch.inference_mode()
def original(panel,ids,i,raw=False):
    # Read pre-gate outputs so that changing the warning threshold really changes eligibility.
    lib=driver.COMPONENTS[i]
    data=driver.Batches(panel,i,torch.device('cpu'))
    fit=lib.build(i,panel).eval()
    if raw and i==13: fit.priors=torch.tensor(masked_prior(panel,'v1'))
    acc=[]
    for seed in SEEDS:
        fit.load_state_dict(torch.load(driver.ROOT/f'runs/d{i:02d}_{seed}/model.pt',map_location='cpu',weights_only=True))
        out=[]
        for sel in torch.tensor(ids).split(1024):
            x,ctx,_=data.batch(sel,False)
            f=fit(x,ctx)
            o=torch.sigmoid(f['event']) if i==4 else lib.score(i,f,x,ctx)
            out.append(o.numpy())
        acc.append(np.concatenate(out))
    return np.mean(acc,axis=0)
def rank_scores(mat,prev,history=None):
    vals=[]
    for k,s in enumerate(mat):
        v=np.where(prev,-1e20,s)
        if history is None: q=rank(v)
        else:
            h=np.sort(history[k])
            q=(np.searchsorted(h,v,'left')+np.searchsorted(h,v,'right'))/(2*len(h))
        vals.append(q)
    return .50*vals[0]+.25*vals[1]+.25*np.mean(vals[2:],axis=0)
def select(out,name,score,ids,threshold=.8,frac=.01,hourly=False,panel=p,subset=False):
    now,y,prev,e=stats(panel,ids,threshold)
    assert np.isfinite(score).all()
    if not subset:
        mask=alarm_list(np.where(prev,-1e20,score),275,fraction=frac,hourly=hourly)
    else:
        mask=np.zeros(len(ids),bool)
        day=ids//6600
        for d in np.unique(day):
            ix=np.flatnonzero(day==d)
            use=ix[~prev[ix]]
            mask[use[np.argsort(-score[use],kind='stable')[:int(len(ix)*frac)]]]=True
    assert not np.any(mask&prev)
    hit=(mask&e).sum()
    out.append(dict(model=name,tau=threshold,budget=frac,n=len(ids),alerts=mask.sum(),hits=hit,onsets=e.sum(),precision=hit/mask.sum(),recall=hit/e.sum(),onset_ap=ap(e[~prev],score[~prev]),false=mask.sum()-hit))
    return mask
def pair(ms):
    n,y,prev,e=stats(p,test)
    daily=lambda x:x.reshape(-1,6600).sum(axis=1)
    day=pd.DataFrame({'date':p.time[test[::6600]//275].date,'events':daily(e)})
    for k,m in ms.items(): day[k]=daily(e&m)
    save(day,'daily',False)
    rng=np.random.default_rng(2408)
    sample=((rng.integers(0,59,(5000,9))[:,:,None]+np.arange(7))%59).reshape(5000,-1)[:,:59]
    rows=[]
    for k,m in ms.items():
        if k=='ensemble': continue
        delta=(day.ensemble-day[k]).to_numpy()
        bs=100*delta[sample].sum(axis=1)/day.events.to_numpy()[sample].sum(axis=1)
        lo,hi=np.quantile(bs,[.025,.975])
        rows.append(dict(ref=k,both=sum(m&e&ms['ensemble']),only_ensemble=sum(~m&e&ms['ensemble']),only_ref=sum(m&e&~ms['ensemble']),
                         jan=delta[:31].sum(),feb=delta[31:].sum(),pp=100*delta.sum()/e.sum(),low=lo,high=hi))
    save(rows,'paired')
    errs=e&~ms['ensemble']
    spike=(n<.6)&(y-n>=.3)
    synch=np.repeat(e.reshape(-1,275).sum(axis=1),275)
    rows=[]
    for k,m in [('hit',e&ms['ensemble']),('miss',errs),('abrupt_miss',errs&spike)]:
        rows.append(dict(subset=k,n=m.sum(),abrupt=(spike&m).sum(),simultaneous=(synch[m]>1).sum(),mean=synch[m].mean(),median=np.median(synch[m])))
    save(rows,'test_misses')
def causal():
    raw=copy.copy(p)
    file=ROOT/'数据/causal_hourly.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((B/'causal_source.json').read_text())['derived_sha256']
    with np.load(file) as data:
        assert np.array_equal(data['zones'],p.zones)
        raw.r=data['busy']/p.capacity
    raw.state=raw.r>=.8
    valid=np.isfinite(raw.r)
    good=np.zeros_like(valid)
    good[168:]=np.lib.stride_tricks.sliding_window_view(valid,169,axis=0).all(axis=2)
    ids=test[good.ravel()[test]]
    assert len(ids)==186208
    result=[]
    for pan,mask,name in [(p,False,'published'),(raw,True,'asof')]:
        mat=[views(pan,ids,k,v,raw=mask) for k,v in [('lw02_ao','v1'),('conv_ao','v2')]]+[original(pan,ids,i,mask) for i in (0,4,7,13)]
        z=rank_scores(mat,pan.targets(ids)[2])
        select(result,name,z,ids,panel=pan,subset=True)
    save(result,'causal')
    a=stats(raw,ids)[3]; b=stats(p,ids)[3]
    print('Common events on the same support:',sum(a&b),flush=True)
def run():
    sample()
    buf=A/'replay/runs'
    if not (buf/'neural_final_latest_test.npy').exists():
        subprocess.run([sys.executable,str(ROOT/'实验/run_adr019.py'),'--out',str(buf.parent)],check=True)
    rows=[]; ms={}
    for split,ids in [('val',val),('test',test)]:
        mat=[]
        for name in ['lw02_ao','conv_ao']:
            s=np.mean([np.load(buf/f'{name}_{i}_combined_val.npy') for i in SEEDS],axis=0) if split=='val' else np.load(buf/f'{name}_ensemble_test.npy')
            mat.append(s)
        if split=='val': assert np.allclose(views(p,ids,'lw02_ao','v1',True),mat[0],atol=1e-5)
        for name in ['D00-gate','D04','D07','D13']:
            s=np.load(R/f'improve20/scores/{split}/{name}_ensemble.npy')
            m=select(rows,split+'_'+name,s,ids)
            if split=='test': ms[name]=m
            mat.append(s)
        gate=p.targets(ids)[2]
        f=rank_scores(mat,gate)
        assert np.allclose(f,np.load(buf/f'neural_final_latest_{split}.npy'),atol=2e-7)
        m=select(rows,split+'_ensemble',f,ids)
        assert rows[-1]['hits']==(489 if split=='val' else 632)
        if split=='val': history=np.array([np.where(gate,-1e20,s) for s in mat])
        else: ms['ensemble']=m
    tree=np.load(B/'GB-Eplus_test.npy')
    ms['GB-Eplus']=select(rows,'GB-Eplus',tree,test)
    save(rows,'full')
    pair(ms)
    save(pd.read_csv(A/'replay/cutoff_example.csv'),'cutoff',False)
    rows=[]
    online=rank_scores(mat,gate,history)
    for name,s in [('offline',f),('dec_ecdf',online),('hourly',online),('tree_hourly',tree)]:
        select(rows,name,s,test,hourly='hourly' in name)
    for frac in [.02,.05]:
        select(rows,'offline',f,test,frac=frac)
    for tau in [.7,.9]:
        alt=mat.copy()
        if tau>.8:
            for k,i in [(2,0),(3,4)]:
                full=original(p,test,i)
                alt[k]=np.where(gate,full,mat[k])
        select(rows,'offline',rank_scores(alt,stats(p,test,tau)[2]),test,threshold=tau)
    save(rows,'policies')
    causal()
if __name__=='__main__': run()

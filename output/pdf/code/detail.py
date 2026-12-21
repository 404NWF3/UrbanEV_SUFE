"""Event structure, daily capacity constraints and paired inference."""
from verify import *
from neural_head.error_diag import daily_rank
calib.RUNS=A/'refits/runs'
ids,score,old=calib.load(p,'val')
r,m=daily_rank(score,ids,p.nz)
now,y,h,e=stats(p,ids)
t,z=np.divmod(ids,p.nz)
df=pd.DataFrame(dict(hour=p.time[t[e]],zone=p.zones[z[e]],previous=now[e],target=y[e],rank=r[e],hit=m[e],abrupt=((now<.6)&(y-now>=.3))[e]))
df['hour_total']=df.groupby('hour').zone.transform('size')
df['day']=df.hour.dt.day
df['bin']=pd.cut(df['rank'],[0,66,132,264,528,1320,6600],labels=False)
save(df,'val_events',False)
assert list(df.groupby('bin').size())==[468,175,198,69,74,76]
print(df.groupby('bin').abrupt.agg(['size','sum']))
print('9th',df[df.day==9].groupby('hit').abrupt.agg(['size','sum']))
print('miss excluding Dec 9',df[(df.day!=9)&(~df.hit)].abrupt.mean())
print('miss in 3 high hours',df[df.hour_total>=10].groupby('hour').hit.agg(['size','sum']))
print('hourly cooccurrence',df[~df.hit].hour_total.describe())
out=[]
for label,ix in [('Nov',nov),('Dec',val),('test',test)]:
    ev=stats(p,ix)[3]
    daily=ev.reshape(-1,6600).sum(axis=1)
    hr=ev.reshape(-1,275).sum(axis=1)
    out.append(dict(split=label,days=len(daily),more_than_budget=(daily>66).sum(),peak=daily.max(),day_ev_lost=np.maximum(0,daily-66).sum(),
               max_daily_hits=np.minimum(daily,66).sum(),max_hourly_hits=np.minimum(hr,np.tile([2,3,3,3],len(daily)*6)).sum(),zones=(ev.reshape(-1,275).sum(0)>0).sum(),peak_hour=hr.max()))
save(out,'capacity')
# Check the independent historical tree/neural benchmark, not a proposed method.
def prior_file(split):
    return subprocess.check_output(['git','show',f'858075f:结果/improve20/scores/{split}/D15_ensemble.npy'],cwd=ROOT)
if not (OUT/'historical.csv').exists():
    records=[]
    for split,ix in [('val',val),('test',test)]:
        x=np.load(io.BytesIO(prior_file(split)))
        sel=select(records,split+'_hybrid',x,ix)
        if split=='test': save([dict(hits=int(v)) for v in (sel&stats(p,ix)[3]).reshape(-1,6600).sum(1)],'hybrid_days',False)
    save(records,'historical')
metrics=pd.read_csv(OUT/'daily.csv')
metrics['hybrid']=pd.read_csv(OUT/'hybrid_days.csv').hits
ab=pd.read_csv(OUT/'ablation_days.csv')
assert np.array_equal(ab.final,metrics.ensemble)
metrics['no_list']=ab.matched
metrics['random_point']=ab.ltp_ao
days=((np.random.default_rng(2408).integers(0,59,(5000,9))[:,:,None]+np.arange(7))%59).reshape(5000,-1)[:,:59]
rows=[]
for key in ['D00-gate','D04','D07','D13','GB-Eplus','hybrid','no_list','random_point']:
    x=(metrics.ensemble-metrics[key]).values
    y=metrics.events.values
    lo,hi=np.quantile(100*x[days].sum(axis=1)/y[days].sum(axis=1),[.025,.975])
    rows.append(dict(label=key,jan=sum(x[:31]),feb=sum(x[31:]),pp=100*sum(x)/993,lo=lo,hi=hi))
save(rows,'intervals')
print('9 Dec filtered for final model')
x=np.load(A/'replay/runs/neural_final_latest_val.npy')
sel=alarm_list(x,275)
print(sum(sel&e&(p.time[t].day!=9)),sum(e&(p.time[t].day!=9)),sum(sel&e&(p.time[t].day==9)))
if not (OUT/'tree_scores.csv').exists():
    records=[]
    for split,ix in [('val',val),('test',test)]:
        for variant in ['GB-H-gate','GB-E','GB-Eplus']:
            b=subprocess.check_output(['git','show',f'858075f:结果/improve20/scores/{split}/{variant}_ensemble.npy'],cwd=ROOT)
            x=np.load(io.BytesIO(b))
            select(records,split+'_'+variant,x,ix)
    save(records,'tree_scores')

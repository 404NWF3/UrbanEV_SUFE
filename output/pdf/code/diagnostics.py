"""Supplementary lag regressions, refitted calibration and ensemble ablations."""
from verify import *
def spatial():
    info=pd.read_csv(ROOT/'数据/inf.csv')
    dist=haversine(zone_centers(p))
    W={'k1':weight_matrix(dist,'knn',k=1),'k4':weight_matrix(dist,'knn',k=4),'r5km':weight_matrix(dist,'radius',radius_km=5)}
    W.update({f'station_{k}km':station_graph(p,info,k) for k in (1,2,4)})
    pri=prior_features(p)
    onset=p.state.copy()
    onset[1:] &= ~p.state[:-1]
    r=p.r.astype('float32')
    out=[]
    for split,ids in [('rolling',nov),('val',val)]:
        ix=ids[~p.targets(ids)[2]]
        t,z=np.divmod(ix,275)
        X=demean(np.column_stack([r[t-1,z],r[t-1,z]-r[t-2,z],np.mean([r[t-j,z] for j in range(1,25)],0),np.log1p(p.capacity[z]),np.log1p(p.stations[z]),pri[t,z]]).astype('float32'),t)
        y=demean(onset[t,z],t)
        for label,w in W.items():
            events=onset.astype('float32')@w.T
            for lag in [0,1,2,3]:
                f=events[t-lag,z]
                Z=np.column_stack((X,demean(f,t)))
                beta=np.linalg.lstsq(Z,y,rcond=None)[0]
                v=np.linalg.pinv(Z.T@Z)[:,-1]
                u=np.bincount(t,weights=(Z@v)*(y-Z@beta))
                se=np.sqrt(u@u)
                out.append(dict(split=split,graph=label,lag=lag,coef_sd=beta[-1]*np.std(f),se_sd=se*np.std(f),t=beta[-1]/se))
    results=save(out,'spatial',False)
    for path in ['spatial_within_ols','station_graph_ols']:
        reported=pd.read_csv(D/(path+'.csv')).query("feature=='n_onset_1'")
        join=results.query('lag==1').merge(reported,on=['graph','split'])
        assert len(join)==6 and np.allclose(join.t,join.t_cluster,atol=2e-5)
    print(results.pivot(index=['split','graph'],columns='lag',values='t').round(3))
    print(results.groupby(['split','lag']).coef_sd.agg(['min','max']))
def probe():
    runs=A/'refits/runs'
    calib.RUNS=runs
    out=[]
    for split in ['rolling','val']:
        ids,s,old=calib.load(p,split)
        select(out,split,s,ids)
        for mode in ['prev4','cap3','hour24','prev4_cap3']:
            for method in ['iso','platt']:
                sc=calib.cv_recalibrate(p,ids,s,old,mode,method)
                select(out,split+'_'+mode+'_'+method,sc,ids)
        if split=='val':
            now,y,h,e=stats(p,ids)
            m=alarm_list(s,275)
            abrupt=(now<.6)&(y-now>=.3)
            cnt=np.repeat(e.reshape(-1,275).sum(axis=1),275)
            print('val-point',sum(m&e),sum(~m&e&abrupt),sum(m&e&abrupt),np.mean(cnt[e&~m]),np.mean(cnt[e&m]))
            print('overflow',[(k,int(sum(e&~m&(cnt>=k)))) for k in (2,5,10,20)])
            print('city onsets',[(sum(e&u),cnt[e&u].mean(),np.median(cnt[e&u])) for u in [abrupt,~abrupt]])
    save(out,'calibration')
    rows=[]
    src=tr.BatchSource(p,'cpu')
    buf=A/'replay/runs'
    day={}
    for split,ids in [('val',val),('test',test)]:
        gate=p.targets(ids)[2]
        f=np.load(buf/f'neural_final_latest_{split}.npy')
        def load_final(k):
            if split=='test': return np.load(buf/f'{k}_ensemble_test.npy')
            return np.mean([np.load(buf/f'{k}_{seed}_combined_val.npy') for seed in SEEDS],0)
        base=[load_final('lw02_ao'),load_final('conv_ao')]+[np.load(R/f'improve20/scores/{split}/{k}_ensemble.npy') for k in ['D00-gate','D04','D07','D13']]
        for kind in ['ltp_ao','matched','final']:
            if kind=='final': score=f
            else:
                vals=[]
                for seed in SEEDS:
                    if split=='val': pred=np.load(runs/f'{kind}_{seed}_combined_val.npy')
                    else:
                        fit=MultiView(use_time=True,use_prior=True,use_neigh=False,aux_onset=True)
                        fit.load_state_dict(torch.load(runs/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True))
                        pred=tr.predict(fit,src,ids)
                    vals.append(pred)
                score=rank_scores([np.mean(vals,0)]+base[1:],gate)
            m=select(rows,split+'_'+kind,score,ids)
            if split=='test':
                day[kind]=(m&stats(p,ids)[3]).reshape(59,-1).sum(axis=1)
    save(rows,'ablation')
    save(day,'ablation_days',False)
    tab=pd.read_csv(H/'rolling_nov_only_summary.csv')
    save(tab.query("seed=='17' and model in ['ltp_ao','ltp_s2_ao','sys_ao','boost3_ao','boost6_ao','day1_ao','dayh3_ao','tab_ao','p2_ao','p4_ao','mainon_ao','ctx_ao']")[['model','hits','onset_ap']],'november',False)
if __name__=='__main__':
    spatial()
    probe()

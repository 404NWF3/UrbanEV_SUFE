"""Make the cutoff explanation independently checkable against archived logits."""
from verify import *
@torch.inference_mode()
def cutoff():
    data=pd.read_csv(OUT/'cutoff.csv',parse_dates=['target'])
    ids=p.time.get_indexer(data.target)*p.nz+pd.Index(p.zones).get_indexer(data.zone)
    assert np.isin(ids,test).all()
    source=tr.BatchSource(p,'cpu',prior_version='v1')
    x,tf,nf,pf,tabf,sysf,pr,lc,*_=source.batch(ids)
    rows=[]
    net=MultiView(**{k:v for k,v in SPECS['lw02_ao'].items() if k!='prior_version'}).eval()
    for seed in SEEDS:
        net.load_state_dict(torch.load(R/'ADR019'/f'lw02_ao_{seed}.pt',map_location='cpu',weights_only=True))
        total,logits,w=net(x,tf,nf,pf,pr,lc,tabf,sysf)
        subs=torch.stack([logits[k] for k in net.names],dim=1)*w
        assert torch.allclose(subs.sum(1)+net.bias,total,atol=1e-5)
        for j,d in data.iterrows():
            rows.append(dict(rank=d['rank'],zone=d.zone,seed=seed,**dict(zip(net.names,subs[j].tolist())),bias=net.bias.item(),total=total[j].item()))
    table=save(rows,'branch_case',False)
    mean=table.groupby('rank',sort=False)[['local','time','prior','bias','total']].mean()
    ref=np.load(A/'replay/runs/lw02_ao_ensemble_test.npy')[ids-test[0]]
    assert np.allclose(ref,mean.total,atol=1e-5)
    print(mean,'\n66 minus 67',mean.loc[66]-mean.loc[67])
def compare():
    with np.load(ROOT/'数据/causal_hourly.npz') as f:
        r=f['busy']/p.capacity
    valid=np.isfinite(r)
    ok=np.zeros_like(valid)
    ok[168:]=np.lib.stride_tricks.sliding_window_view(valid,169,axis=0).all(axis=2)
    ix=test[ok.ravel()[test]]
    t,z=np.divmod(ix,p.nz)
    e1=stats(p,ix)[-1]
    e2=(r[t-1,z]<.8)&(r[t,z]>=.8)
    total=np.sum((r[t,z]>=.8)==(p.r[t,z]>=.8))
    save([dict(n=len(t),state_identical=total,agreement=total/len(t),common=sum(e1&e2),published_only=sum(e1&~e2),asof_only=sum(e2&~e1))],'panel_match')

@torch.inference_mode()
def warnings_by_date(split,ids):
    data=pd.read_csv(A/'replay'/f'{split}_alerts.csv',parse_dates=['target'])
    data=data.assign(day=data.target.dt.date).sort_values(['day','rank']).reset_index(drop=True)
    rows=p.time.get_indexer(data.target)*p.nz+pd.Index(p.zones).get_indexer(data.zone)
    assert np.isin(rows,ids).all() and (data.groupby('day').size()==66).all()
    assert (data.previous_rate<.8).all() and data.onset.sum()==(632 if split=='test' else 489)
    assert np.allclose(data[['listwise','conv','D00-gate','D04','D07','D13']].sum(axis=1),data.score,rtol=0,atol=3e-7)
    source=tr.BatchSource(p,'cpu',prior_version='v1')
    x,tf,nf,pf,tabf,sysf,pr,lc,*_=source.batch(rows)
    mat=[]
    net=MultiView(**{k:v for k,v in SPECS['lw02_ao'].items() if k!='prior_version'}).eval()
    for seed in SEEDS:
        net.load_state_dict(torch.load(R/'ADR019'/f'lw02_ao_{seed}.pt',map_location='cpu',weights_only=True))
        total,logits,w=net(x,tf,nf,pf,pr,lc,tabf,sysf)
        subs=torch.stack([logits[k] for k in net.names],dim=1)*w
        mat.append(torch.cat([subs,net.bias.expand(len(rows),1),total.reshape(-1,1)],1))
    res=torch.stack(mat).mean(0).numpy()
    arch=A/'replay/runs'
    raw=(np.load(arch/'lw02_ao_ensemble_test.npy') if split=='test' else
         np.mean([np.load(arch/f'lw02_ao_{seed}_combined_val.npy') for seed in SEEDS],axis=0))
    assert np.allclose(res[:,-1],res[:,:4].sum(1),atol=1e-5)
    assert np.allclose(res[:,-1],raw[rows-ids[0]],atol=1e-5)
    data=data[['target','zone','rank','previous_rate','onset','score','listwise','conv','D00-gate','D04','D07','D13']]
    data.columns=['目标整点','区域编号','离线日排名','前态不可用率','实际新发','融合分数','列表排序加权分位','卷积增强加权分位',
                  '高位分类加权分位','转移双头加权分位','卷积修正加权分位','分层先验加权分位']
    data[['局部贡献','周期贡献','先验贡献','截距','列表排序原始得分']]=res
    data.insert(4,'目标不可用率',p.r.ravel()[rows])
    data.to_csv(OUT/(split+'_alerts.csv'),index=False,encoding='utf-8-sig')
    print('Verified',split,len(rows),'ranked alerts')
if __name__=='__main__':
    cutoff()
    compare()
    warnings_by_date('test',test)
    warnings_by_date('val',val)

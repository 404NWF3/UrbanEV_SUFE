"""Make a compact table of the retained references and check all four manuscript tables."""
from pathlib import Path
import re,json
import pandas as pd
import numpy as np

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'evidence'
ROOT=BASE.parents[1]
H=ROOT/'结果/neural_head'
def load(stem):
    return pd.read_csv(DATA/(stem+'.csv'))
def table3():
    def find(df,a,b):
        return df[(df.model==a)&(df.split==b)].iloc[0]
    gather=[]
    for file,key in [('tree_scores','GB-H-gate'),('tree_scores','GB-E'),('tree_scores','GB-Eplus'),
            ('full','D00-gate'),('full','D04'),('full','D07'),('full','D13'),('source','old4'),
            ('source','d00-ensemble'),('source','ltp_ao'),('historical','hybrid'),('full','ensemble')]:
        if key=='old4':
            frame=pd.read_json(H/'final_ensemble_latest.json')
            a,b=find(frame,key,'val'),find(frame,key,'test')
        elif key=='d00-ensemble':
            a=pd.read_csv(H/'validation_summary.csv').set_index('model').loc[key]
            b=pd.read_json(H/'test_summary.json').set_index('model').loc[key]
        elif key=='ltp_ao':
            a=find(pd.read_json(H/'final_ensemble_summary.json'),key,'val')
            b=pd.read_json(H/'test_summary.json').set_index('model').loc[key+'-ensemble']
        else:
            frame=load(file).set_index('model')
            a,b=frame.loc['val_'+key],frame.loc['test_'+key]
        gather.append(dict(model=key,val_hits=int(a.hits),val_ap=a.onset_ap,hits=int(b.hits),recall=b.hits/993,
                           precision=b.hits/3894,onset_ap=b.onset_ap,false=int(3894-b.hits)))
    pd.DataFrame(gather).to_csv(DATA/'comparison.csv',index=False)
if (H/'final_ensemble_summary.json').exists(): table3()
tex=(BASE/'首次越线预警.tex').read_text()
tabs=re.findall(r'\\begin\{tabular\*\}(.+?)\\end\{tabular\*\}',tex,re.S)
def parse(tab):
    val=[]
    for line in tabs[tab].splitlines():
        if 'multicolumn' in line or '&' not in line or not re.search(r'&\s*(?:\\textbf\{)?\d',line): continue
        cells=line.replace('\\,','').replace('\\textbf{','').replace('}','').replace('\\\\','').split('&')
        val.append([item.strip() for item in cells[1:]])
    return val
def confirm(tab,expected):
    actual=parse(tab)
    assert len(expected)==len(actual),(tab+1,len(expected),len(actual))
    for i,(a,b) in enumerate(zip(actual,expected)):
        if tab==3: a=a[1:]
        assert a==b,(tab+1,i,a,b)
    print(f'Table {tab+1}: {len(expected)} data rows checked')
fmt=lambda a:f'{a:.4f}'
pct=lambda a:f'{a*100:.2f}'
cnt=lambda a:str(int(a))
confirm(0,[[cnt(v) for v in (s.n,s.n00,s.n01,s.n10,s.n11)]+[fmt(s.corr)] for s in load('splits').itertuples()])
rows=[]
for i,x in enumerate(load('sample').iloc[:13].itertuples()):
    count=lambda a:f'{a:.1f}' if 6<=i<=11 else cnt(a)
    rows.append(['—' if np.isnan(x.rmse) else fmt(x.rmse),fmt(x.ap),pct(x.precision),count(x.fp),count(x.hits),pct(x.onset_recall),fmt(x.onset_ap)])
confirm(1,rows)
confirm(2,[[cnt(x.val_hits),cnt(x.hits),pct(x.recall),pct(x.precision),fmt(x.onset_ap),cnt(x.false)] for x in load('comparison').itertuples()])
seen=pd.concat([load(f)[['model','hits','onset_ap']] for f in ('november_point','november_refit','calibration')]).set_index('model')
groups=[['ltp_ao'],['ltp_s2_ao'],['sys_ao'],['boost3_ao','boost6_ao'],['day1_ao','dayh3_ao'],['tab_ao'],['p2_ao'],['p4_ao'],['lw02_p2','lwc_ao'],['lg_ao'],['rolling'],['rolling_prev4_platt','rolling_prev4_iso'],['rolling_cap3_platt','rolling_cap3_iso'],['rolling_prev4_cap3_platt']]
confirm(3,[[' / '.join(cnt(seen.loc[n,'hits']) for n in names),' / '.join(fmt(seen.loc[n,'onset_ap']) for n in names)] for names in groups])
keys=list(dict.fromkeys(k for seg in re.findall(r'\\cite\{([^}]+)\}',tex) for k in seg.split(',')))
assert keys==re.findall(r'\\bibitem\{([^}]+)\}',tex) and len(keys)==22
assert tex.count('\\graph{')==4 and tex.count('\\section{')==7
print('Citation order and counts checked')

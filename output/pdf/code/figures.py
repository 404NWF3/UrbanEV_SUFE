"""Regenerate all four quantitative figures and run physical-layout preflights."""
from pathlib import Path
import sys, subprocess
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import font_manager as fm
BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'evidence'
ART=BASE/'figures'
QA=BASE/'qa'
for folder in (ART,QA): folder.mkdir(exist_ok=True)
CHECK=BASE.parents[1]/'.agents/skills/nature-figure/scripts'
sys.path.insert(0,str(CHECK))
from audit_panel_alignment import require_matplotlib_panel_alignment
INK='#1D3241'
BLUE='#355E86'
PALE='#A8C3D8'
LIGHT='#D6DFE6'
TEAL='#007A72'
ORANGE='#C65B30'
GRID='#DFE6E9'
GREY='#627686'
font=next(n for n in ['Arial Unicode MS','Microsoft YaHei','Noto Sans CJK SC','Hiragino Sans GB'] if n in {f.name for f in fm.fontManager.ttflist})
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':[font,'Arial','DejaVu Sans'],
'font.size':8,'axes.unicode_minus':False,'axes.labelsize':8,'xtick.labelsize':7.6,'ytick.labelsize':7.7,
'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False,
'axes.spines.left':False,'axes.linewidth':.65,'axes.edgecolor':GREY,'legend.frameon':False,
'axes.labelpad':3.2,'axes.axisbelow':True,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,
'ytick.color':INK,'ytick.major.size':0,'xtick.major.size':2.3,'xtick.major.width':.65,
'xtick.major.pad':3,'ytick.major.pad':4,'legend.fontsize':7.4,'lines.linewidth':1.25,
'legend.handlelength':1.0,'legend.handletextpad':.33,'legend.columnspacing':.95})
def read(name):
    return pd.read_csv(DATA/(name+'.csv'))
def frame(titles,h=57,left=21,gap=11,right=5,top=15,bottom=12):
    width=164
    f,axes=plt.subplots(1,2,figsize=(width/25.4,h/25.4),dpi=300)
    w=(width-left-gap-right)/2
    f.subplots_adjust(left=left/width,right=1-right/width,top=1-top/h,bottom=bottom/h,wspace=gap/w)
    for a,c,title in zip(axes,'ab',titles):
        a.grid(axis='x',linewidth=.48,color=GRID)
        ht=1+min(.335,(top-3.8)/(h-top-bottom))
        a.text(0,ht,c,weight='bold',size=10.5,transform=a.transAxes,ha='left',va='center',fontfamily='DejaVu Sans')
        a.text(4.7/w,ht,title,size=9.1,transform=a.transAxes,ha='left',va='center',fontfamily=font)
    return f,*axes
def guide(ax,handles,level=1.045):
    ax.legend(handles=handles,loc='lower left',bbox_to_anchor=(0,level),ncol=len(handles),borderaxespad=0,borderpad=0)
def square(color,name): return Patch(facecolor=color,edgecolor='none',label=name)
def dot(color,name,marker='o'):
    return Line2D([],[],color=color,marker=marker,ms=4.3,lw=0,label=name)
def write(f,num):
    stem=f'fig{num}'
    f.canvas.draw()
    require_matplotlib_panel_alignment(f,json_out=str(QA/(stem+'.alignment.json')),
        overlay_svg=str(QA/(stem+'.alignment.svg')),tolerance_pt=1.5,gutter_tolerance_pt=1.5,
        require_panel_labels=True,strict=True)
    f.savefig(ART/(stem+'.pdf'),facecolor='white')
    f.savefig(ART/(stem+'.svg'),facecolor='white')
    f.savefig(ART/(stem+'.png'),dpi=600,facecolor='white')
    plt.close(f)
    for script,extra in [('audit_pdf_text',['--min-pt','5']),('audit_figure_collisions',[
        '--json-out',str(QA/(stem+'.collision.json')),'--overlay-pdf',str(QA/(stem+'.collision.pdf'))])]:
        r=subprocess.run([sys.executable,str(CHECK/(script+'.py')),str(ART/(stem+'.pdf')),*extra],
            capture_output=True,text=True)
        print(stem,r.stdout[:480],r.stderr[:180],flush=True)
        if script=='audit_pdf_text': (QA/(stem+'.glyphs.txt')).write_text(r.stdout.replace(str(ART)+'/',''))
        r.check_returncode()
    report=QA/(stem+'.collision.json')
    report.write_text(report.read_text().replace(str(BASE)+'/',''))
def one():
    keys=['persist','day','week','lrl2','rf','gb4']
    trans=read('transitions').set_index('model').loc[keys]
    data=read('sample').set_index('model').loc[keys]
    y=np.arange(6)[::-1]
    f,a,b=frame(['全域名单的四类转移','相同分数下的新发命中数'],h=57,left=20,gap=11,right=5)
    a.set_yticks(y,['持续值','昨日同刻','上周同刻','Logistic','随机森林','LightGBM'])
    off=np.zeros(6)
    colors=[BLUE,PALE,LIGHT,ORANGE]
    for col,c in zip(['persistent','recovery','stay_normal','onset'],colors):
        values=trans[col].to_numpy()/3894*100
        a.barh(y,values,height=.60,left=off,color=c)
        off+=values
    a.set(xlim=(0,100),xticks=[0,20,40,60,80,100],xlabel='占全部预警的比例（%）')
    guide(a,[square(c,l) for c,l in zip(colors,['持续高位','回落','持续正常','新发'])])
    b.hlines(y[:-1],data.hits.iloc[:-1],data.gate.iloc[:-1],color='#93A7B2',lw=1.2)
    b.hlines(0,88,552,color='#93A7B2',lw=1.2)
    b.scatter(data.hits,y,c=ORANGE,marker='o',s=22,zorder=3)
    b.scatter(data.gate,y,c=TEAL,marker='D',s=20,zorder=3)
    b.set(xlim=(-12,615),xticks=[0,100,200,300,400,500,600],yticks=[],xlabel='测试期新发命中数（次）')
    b.xaxis.get_gridlines()[-1].set_visible(False)
    guide(b,[dot(ORANGE,'全域排序'),dot(TEAL,'前态门控','D')])
    b.text(43,0,'22',ha='left',va='center',color=ORANGE,fontsize=8)
    b.text(574,0,'552',ha='left',va='center',color=TEAL,fontsize=8)
    for ax in [a,b]:ax.set_ylim(-.55,5.55)
    write(f,1)
def two():
    df=read('val_events')
    f,a,b=frame(['新发前一小时的不可用率','漏检事件在日榜中的位置'],h=60,left=13,gap=24,right=5)
    a.grid(False)
    a.grid(axis='y',color=GRID,lw=.5)
    for m,c in [(True,BLUE),(False,ORANGE)]:
        values=np.sort(df.loc[df.hit==m,'previous'].values)
        a.step(np.r_[0,values,.8],np.r_[0,np.arange(1,len(values)+1)/len(values)*100,100],where='post',color=c,lw=1.4)
    a.set(xlim=(0,.8),xticks=[0,.2,.4,.6,.8],ylim=(0,104),yticks=[0,25,50,75,100],xlabel='前态不可用率')
    a.set_yticklabels(['0','25%','50%','75%','100%'])
    guide(a,[Line2D([],[],c=BLUE,lw=1.5,label='命中 468 次'),Line2D([],[],c=ORANGE,lw=1.5,label='漏检 592 次')])
    z=df[~df.hit].groupby('bin').abrupt.agg(['sum','size'])
    yy=np.arange(5)[::-1]
    b.barh(yy,z['sum'],height=.59,color=ORANGE)
    b.barh(yy,z['size']-z['sum'],left=z['sum'],height=.59,color=PALE)
    b.set(xlim=(0,215),xticks=[0,50,100,150,200],ylim=(-.5,4.5),xlabel='漏检数（次）')
    b.set_yticks(yy,['67–132','133–264','265–528','529–1320','1321 及以后'])
    guide(b,[square(ORANGE,'低位突升'),square(PALE,'其他新发')])
    write(f,2)
def three():
    f,a,b=frame(['高位树的特征增量','最后一个名额的分差'],h=55,left=22,right=5,gap=23,top=10,bottom=12)
    table=read('fusion/metrics')
    m=table[(table.split=='test') & ~table.hourly].set_index('model')
    hits=m.loc[['base','load','high'],'hits'].to_numpy()
    y=np.arange(3)[::-1]
    a.set_yticks(y,['基础统计','加充电负荷','再加价格'])
    a.grid(False)
    a.hlines(y,550,hits,lw=1.4,color=PALE)
    a.scatter(hits,y,color=BLUE,s=22,zorder=4)
    for i,v in zip(y,hits): a.text(v+6,i,str(v),ha='left',va='center',size=8)
    a.set(xlim=(550,735),xticks=[550,600,650,700],xlabel='测试期新发命中数（次）')
    c=read('fusion/test_top67').iloc[65:67]
    diff=(c.iloc[0][['tree_part','neural_part','score']]-c.iloc[1][['tree_part','neural_part','score']]).astype(float).values*1e4
    b.axvline(0,lw=.72,c=GREY)
    b.barh(y,diff,height=.48,color=[TEAL if x>0 else ORANGE for x in diff])
    b.set_yticks(y,['树端','序列端','合计'])
    lim=max(abs(diff))
    b.set(xlim=(-lim*1.05,lim*1.05),xlabel='第 66 名减第 67 名（万分之一）')
    for ax in [a,b]: ax.set_ylim(-.55,2.55)
    write(f,3)


def four():
    f,a,b=frame(['相对六路神经集成的累计净命中','相对各对照的新发召回率差'],h=59,left=12,gap=29,right=5,top=15,bottom=12)
    d=read('fusion/daily')
    a.grid(False)
    a.grid(axis='y',lw=.5,color=GRID)
    a.axhline(0,lw=.7,c=GREY)
    a.axvline(31.5,lw=.75,c=GREY,ls='--')
    for suffix,c in [('',TEAL),('_hourly',BLUE)]:
        gap=(d['fusion'+suffix]-d['old'+suffix]).cumsum()
        a.step(np.arange(1,60),gap,where='post',lw=1.35,color=c)
    guide(a,[Line2D([],[],c=TEAL,lw=1.5,label='离线日榜'),Line2D([],[],c=BLUE,lw=1.5,label='逐小时回放')])
    a.set_xticks([1,16,32,46,59],['1/1','1/16','2/1','2/15','2/28'])
    a.set(xlim=(0,60),xlabel='测试日期（月 / 日）')
    t=read('fusion/pairs').set_index('ref').loc[['old','neural','high','old_hourly','neural_hourly','high_hourly']]
    y=np.arange(6)[::-1]
    b.axvline(0,color=GREY,ls='--',lw=.7,zorder=1)
    for i,row in zip(y,t.itertuples()):
        b.errorbar(row.pp,i,xerr=[[row.pp-row.lo],[row.hi-row.pp]],fmt='o',ms=4.0,
                   c=TEAL if i>=3 else BLUE,elinewidth=1.05,capsize=2,capthick=.85)
    b.set_yticks(y,['六路神经集成','序列端','高位树']*2)
    guide(b,[dot(TEAL,'离线日榜'),dot(BLUE,'逐小时回放')])
    b.set(ylim=(-.65,5.65),xlabel='本文模型减去对照（百分点）')
    write(f,4)
if __name__=='__main__':
    for fn in (one,two,three,four):
        if len(sys.argv)==1 or fn.__name__ in sys.argv[1:]: fn()

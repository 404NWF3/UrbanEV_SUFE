"""Vector figures for the paper, generated from the published result tables."""
from pathlib import Path
from data import OUT, FIG
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Use the Song face used by the paper, with TeX's Fandol face as the portable fallback.
import shutil
import subprocess

for family in ("SimSun", "Songti SC", "Noto Serif CJK SC", "Source Han Serif SC"):
    try:
        font_manager.findfont(family, fallback_to_default=False)
        break
    except ValueError:
        continue
else:
    lookup = shutil.which("kpsewhich")
    font_path = subprocess.check_output([lookup, "FandolSong-Regular.otf"], text=True).strip() if lookup else ""
    if not font_path or not Path(font_path).is_file():
        raise RuntimeError("Install a Chinese Song/serif font or the TeX Fandol fonts to redraw figures.")
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()

mpl.rcParams.update({
    "font.family": ["STIXGeneral", family], "mathtext.fontset": "cm",
    "font.size": 8.8, "axes.labelsize": 9, "axes.titlesize": 9.1,
    "axes.unicode_minus": False, "pdf.fonttype": 42,
    "axes.edgecolor": "#4b504e", "axes.linewidth": .55,
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.color": "#252a28", "ytick.color": "#252a28", "text.color": "#202321",
    "legend.frameon": False, "legend.fontsize": 8.2,
    "savefig.facecolor": "white", "lines.linewidth": 1.35,
})
BLUE, TEAL, GOLD, GRAY = "#3C6E9F", "#1F6E64", "#B85C38", "#65716D"


def grid(ax):
    ax.grid(axis="y", color="#dfe3e1", linewidth=.45)
    ax.set_axisbelow(True)
    ax.tick_params(direction="in", length=2.8, width=.55, pad=3)


monthly = pd.read_csv(OUT/"eda_by_month.csv")
events = pd.read_csv(OUT/"episodes.csv")
complete = events.loc[~events.censored,"length"]
fig,(ax,bx) = plt.subplots(1,2,figsize=(6.3,2.30),gridspec_kw={"width_ratios":[1.15,1]})
fig.subplots_adjust(left=.086,right=.985,bottom=.21,top=.84,wspace=.36)
x = np.arange(len(monthly))
ax.plot(x,monthly.positive_pct,"o-",color=TEAL,label="高不可用",ms=3.5)
ax.plot(x,monthly.onset_pct,"s--",color=GOLD,label="其中新发",ms=4)
ax.set_xticks(x,["22/09","10","11","12","23/01","02"])
ax.set(xlabel="目标月份",ylabel="占区域小时的比例（%）",ylim=(0,2.22))
ax.legend(loc="center left",bbox_to_anchor=(.02,.52),ncol=2,handlelength=1.45,columnspacing=.7,borderaxespad=0.)
ax.set_title("(a) 逐月发生率",pad=4)
grid(ax)
groups = [complete.eq(1),complete.eq(2),complete.between(3,6),complete.between(7,23),complete.ge(24)]
vals = np.array([group.mean()*100 for group in groups])
bars=bx.bar(np.arange(5),vals,width=.65,color=[TEAL,"#94AEA4","#94AEA4","#94AEA4","#94AEA4"],edgecolor="#566d63",linewidth=.45)
bx.bar_label(bars,fmt="%.1f",fontsize=7.6,padding=2)
bx.set_xticks(range(5),["1","2","3–6","7–23","≥24"])
bx.set(xlabel="连续高不可用时长（小时）",ylabel="完整事件占比（%）",ylim=(0,72))
bx.set_title("(b) 连续事件时长",pad=4)
grid(bx); fig.savefig(FIG/"episodes.pdf");plt.close(fig)

case = pd.read_csv(OUT/"case.csv")
fig,(ax,bx)=plt.subplots(2,1,figsize=(6.3,2.5),sharex=True,gridspec_kw={"height_ratios":[1.35,1]})
fig.subplots_adjust(left=.094,right=.982,bottom=.18,top=.86,hspace=.17)
x=case.offset
ax.plot(x,case.actual,color=TEAL,marker="o",ms=2.9,label="实际比例")
ax.plot(x,case.persist,color=GRAY,ls=":",label="持续值预测")
ax.plot(x,case.patch,color=BLUE,ls="--",label="PatchTST 连续预测")
ax.axhline(.8,color="#656565",ls="-.",lw=.85,label="事件阈值 0.8")
ax.set(ylabel="不可用比例",ylim=(-.04,1.08),yticks=[0,.5,1])
ax.legend(loc="lower left",bbox_to_anchor=(0,1.0),ncol=4,handlelength=2,columnspacing=1.15,borderaxespad=0)
bx.plot(x,case.event_score,color=GOLD,marker=".",ms=3.2)
hit=case.event_alert
bx.scatter(x[hit],case.event_score[hit],color=GOLD,marker="^",s=28,label="进入当日名单",zorder=4)
bx.legend(loc="upper right",borderaxespad=.2)
bx.set(ylabel="加权分类分数",xlabel="距新发时刻的小时数",ylim=(-.04,1.08),yticks=[0,.5,1],xlim=(-12.4,12.4))
bx.set_xticks([-12,-8,-4,0,4,8,12])
for a in (ax,bx):
    a.axvline(0,color="#87949b",lw=.8,ls=":")
    grid(a)
fig.savefig(FIG/"case.pdf");plt.close(fig)

metrics = pd.read_csv(OUT/"test_metrics.csv").set_index("model")
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.3,2.40),gridspec_kw={"width_ratios":[1.07,1]})
fig.subplots_adjust(left=.085,right=.985,bottom=.21,top=.84,wspace=.35)
for variant,color,marker in (("A",BLUE,"o"),("B",GRAY,"s"),("C",TEAL,"D"),("D",GOLD,"^")):
    m=metrics.loc[f"{variant}_17"]
    ax.plot(m.onset_recall*100,m.precision*100,marker=marker,color=color,ms=5)
    ax.annotate(variant,(m.onset_recall*100,m.precision*100),xytext=(4,-5) if variant=="A" else (4,3),textcoords="offset points",fontsize=9,color=color)
    x=np.arange(3)
    y=[100*metrics.loc[f"{variant}_{s}","onset_recall"] for s in (17,29,43)]
    bx.plot(x,y,marker=marker,color=color,ms=4,ls="--" if variant in ("B","D") else "-",label=variant)
for model,label,offset in (("gbfull","全量提升树",(5,6)),("day","昨日同刻",(-32,-11))):
    m=metrics.loc[model]
    ax.scatter(m.onset_recall*100,m.precision*100,s=26,color=GRAY,marker="x")
    ax.annotate(label,(m.onset_recall*100,m.precision*100),xytext=offset,textcoords="offset points",fontsize=7.5,color=GRAY)
ax.set(xlabel="新发召回率（%）",ylabel="名单精确率（%）",xlim=(0,36),ylim=(62,103))
bx.set(xlabel="预先指定的随机种子",ylabel="新发召回率（%）",xlim=(-.15,2.15),ylim=(0,40))
bx.set_xticks(range(3),["17","29","43"])
ax.set_title("(a) 全域日预算，种子 17",pad=4)
bx.set_title("(b) 不同训练种子",pad=4)
bx.legend(ncol=4,loc="upper center",bbox_to_anchor=(.50,.985),handlelength=1.05,columnspacing=.6,borderaxespad=0)
for a in (ax,bx):grid(a)
fig.savefig(FIG/"tradeoff.pdf");plt.close(fig)


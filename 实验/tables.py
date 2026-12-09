"""Render numeric LaTeX rows directly from the auditable CSV files."""
from data import OUT, FIG
import numpy as np
import pandas as pd

macros = []
def rows(name, values, space_before=()):
    lines = []
    for index, row in enumerate(values):
        if index in space_before:
            lines.append(r"\addlinespace[2pt]")
        lines.append(" & ".join(map(str, row)) + r" \\")
    body = "\n".join(lines)
    macros.append("\\newcommand{\\" + name + "}{%\n" + body + "\n}")
def num(n):
    return f"{int(n):,}"
def dec(x,k=3):
    return f"{x:.{k}f}" if pd.notna(x) else r"\textemdash"
def pct(x):
    return f"{x*100:.2f}"

eda = pd.read_csv(OUT/"split_eda.csv").set_index("split")
rows("SplitRows", [[label, num(t.n),dec(t["median"]),dec(t.p95),dec(t.positive_pct,2),
                    num(t.stay_normal),num(t.persistent),num(t.onset),num(t.recovery)]
                   for group,label in (("train","训练"),("val","验证"),("test","测试"))
                   for t in [eda.loc[group]]])
m = pd.read_csv(OUT/"test_metrics.csv").set_index("model")
order = [("persist","持续值","当前"),("day","昨日同刻","日滞后"),("week","上周同刻","周滞后"),
         ("lrhist",r"Logistic $L_2$","H"),("lrweak","Logistic 弱惩罚","全特征"),
         ("lrl1",r"Logistic $L_1$","全特征"),("lrl2",r"Logistic $L_2$","全特征"),
         ("rf","随机森林","全特征"),("gb1","LightGBM","H"),("gb4","LightGBM","全特征"),
         ("gbfull","LightGBM 全量","全特征"),("A_17","紧凑版 PatchTST","历史窗"),("X_17","xPatch","历史窗")]
rows("ModelRows", [[label,source,dec(t.ap),dec(t.onset_ap),pct(t.precision),int(t.hits),dec(t.mae,4),dec(t.rmse,4)]
                   for key,label,source in order for t in [m.loc[key]]], space_before=(3,7,11))
v = pd.read_csv(OUT/"tab_validation.csv")
selected = pd.read_csv(OUT/"tab_locked.csv").set_index("model")
rows("FeatureRows", [[name, int(t.features),dec(fixed.onset_ap),int(t.param),dec(q.ap),dec(q.onset_ap),int(q.hits)]
                     for i,name in enumerate(("历史 H","H＋日历","再加区域属性","再加全市历史"),1)
                     for key in [f"gb{i}"] for t in [selected.loc[key]] for q in [m.loc[key]]
                     for fixed in [v[(v.model==key)&(v.param==15)].iloc[0]]])
trans = pd.read_csv(OUT/"test_transitions.csv").set_index(["model","state"])
rows("TransitionRows", [[label,num(a.n),dec(a.mean_current),dec(a.mean_actual),dec(a.mean_prediction),
                        num(a.alerted),num(c.alerted),num(d.alerted)]
                        for state,label in (("stay_normal","持续正常"),("persistent","持续高位"),
                                            ("onset","新发"),("recovery","恢复"))
                        for a,c,d in [(trans.loc["A_17",state],trans.loc["C_17",state],trans.loc["D_17",state])]])
rows("AblationRows", [[label,dec(t.ap),dec(t.onset_ap),num(t.hits),pct(t.onset_recall),pct(t.precision),
                       pct(t.recall),num(t.fp),dec(t.rmse,4)]
                       for variant,label in (("A","A 连续"),("B","B 分类"),("C","C 双头"),("D","D 双头加权"))
                       for t in [m.loc[f"{variant}_17"]]])
budget=pd.read_csv(OUT/"budget.csv")
transfer=pd.read_csv(OUT/"threshold_transfer.csv")
normal=pd.read_csv(OUT/"normal_only_policy.csv")
robust=[]
def sensitivity(label, table):
    selected=table.set_index("model")
    return [label, num(selected.loc["A_17","onsets"])] + [num(selected.loc[key,"hits"]) for key in ("A_17","C_17","D_17","gbfull")]
for frac in (.01,.02,.05):
    robust.append(sensitivity(f"全域日选 {int(frac*100)}\\%", budget[(budget.budget==frac)&(~budget.hourly)]))
robust.append(sensitivity("逐小时分配，每日 66 条",budget[budget.hourly]))
robust.append(sensitivity("仅当前正常，每日 66 条",normal))
for tau in (.7,.9):
    robust.append(sensitivity(f"标签 $\\tau={tau}$，日选 1\\%",transfer[transfer.tau==tau]))
rows("RobustRows",robust)

if (OUT/"causal_comparison.csv").exists():
    raw=pd.read_csv(OUT/"causal_comparison.csv").set_index(["source","model"])
    cover=pd.read_csv(OUT/"causal_coverage.csv").set_index("split").loc["test"]
    rows("CausalRows", [[label,num(raw.loc[(src,"A"),"onsets"])]
                        + [num(raw.loc[(src,v),"hits"]) for v in ("A","C","D")]
                        for src,label in (("published","公开清洗／原模型"),
                                          ("frozen_on_past","仅用过去／原权重"),
                                          ("past_only","仅用过去／重新拟合"))])
    for label,number in (("CausalSample",num(cover.eligible)),
                         ("CausalShare",f"{100*cover.eligible/cover.all_n:.1f}"),
                         ("CausalMatch",f"{100*cover.state_agreement:.2f}"),
                         ("CausalAlerts",num(raw.loc[("past_only","A"),"alerts"]))):
        macros.append("\\newcommand{\\"+label+"}{"+number+"}")

(FIG/"result_rows.tex").write_text("% Generated from 结果/*.csv by 实验/tables.py\n" + "\n\n".join(macros)+"\n",encoding="utf-8")


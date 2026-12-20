#!/usr/bin/env python3
"""Rebuild the four paper figures from the retained UrbanEV results."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "图表"
OUT.mkdir(exist_ok=True)
blue_main, blue_sec, teal = "#0F4D92", "#3775BA", "#42949E"
red_strong, red_soft, green, violet = "#B64342", "#E9A6A1", "#4F9D69", "#9A4D8E"
neutral_dark, neutral_mid, neutral_light, ink = "#4D4D4D", "#767676", "#D5D8DC", "#272727"
B, C, T, R, M, L = blue_main, blue_sec, teal, red_strong, neutral_mid, neutral_light
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial Unicode MS", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
    "axes.axisbelow": True, "axes.edgecolor": neutral_dark, "text.color": ink,
    "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "grid.alpha": .22, "grid.linewidth": .45, "grid.linestyle": "--",
    "legend.frameon": False, "legend.fontsize": 6.5, "legend.handlelength": 1.1,
    "legend.handletextpad": .4, "legend.columnspacing": 1, "legend.borderaxespad": .2,
    "lines.linewidth": .95, "axes.labelpad": 3,
})


def csv(name):
    return pd.read_csv(ROOT / "结果" / (name + ".csv"))


def neural(name):
    return pd.DataFrame(json.loads((ROOT / "结果/neural_head" / (name + ".json")).read_text()))


def diag(name):
    return csv("neural_head/diagnostics/" + name)


latest = neural("final_ensemble_latest").set_index(["split", "model"])


def label(ax, x, y, s, color=ink, size=6.5, ha="center", **kw):
    return ax.text(x, y, s, color=color, fontsize=size, ha=ha, va="center", **kw)


def leader(ax, xy, pos, s, color=ink, ha="left"):
    ax.annotate(s, xy, pos, fontsize=6.4, ha=ha, va="center", color=color,
                arrowprops=dict(arrowstyle="-", color=color, lw=.5, shrinkA=1, shrinkB=3))


def layout(height, titles, left=31, width=111, gap=46, bottom=29, top=21):
    """Position panels and headings in physical points."""
    h = height * 72
    fig = plt.figure(figsize=(6.5, height), dpi=150)
    axes = []
    for i, title in enumerate(titles):
        x = left + i * (width + gap)
        w = width
        ax = fig.add_axes([x / 468, bottom / h, w / 468, (h - bottom - top) / h])
        tag = chr(97 + i)
        ax.set_gid(tag)
        dx = -min(26, left - 4)
        y = 1 + (top - 11) / (h - bottom - top)
        ax.text(dx / w, y, tag, transform=ax.transAxes, fontsize=9.5,
                fontfamily="DejaVu Sans", weight="bold", color=ink)
        ax.text((dx + 12) / w, y, title, transform=ax.transAxes, fontsize=7.5)
        axes.append(ax)
    return fig, axes


def export(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def mismatch():
    fig, (a, b, c) = layout(2.25, ["时间相关性与高位概率", "全域排序下的预警去向", "相同分数，改变候选资格"])
    acf = csv("分析/autocorrelation_full").query("split=='test'").set_index("lag").correlation
    a.plot(acf.index, acf, color=B)
    a.set(xlim=(-3, 174), ylim=(0, 1.18), xticks=[1, 24, 72, 120, 168],
          yticks=[.5, .7, .9], xlabel="滞后时间（小时）")
    a.set_ylabel("测试集自相关系数", color=B)
    a.tick_params(axis="y", colors=B)
    a.spines["left"].set_color(B)
    a.grid(axis="y")
    for lag, pos in zip([1, 24, 168], [(13, 1.031), (49, .95), (151, .839)]):
        a.plot(lag, acf[lag], "o", ms=3, color=B)
        leader(a, (lag, acf[lag]), pos, f"{acf[lag]:.3f}", B, "center")
    one = csv("分析/autocorrelation").query("lag==1").set_index("split").correlation
    label(a, 96, 1.133, f"滞后 1 h   训练 {one.train:.3f}   验证 {one.val:.3f}", size=6.2)
    p = csv("分析/transition_by_level").query("split=='test'")
    inset = a.inset_axes([.025, .025, .96, .351])
    inset.set_axis_off()
    inset.set(xlim=(-.5, 5.5), ylim=(-48, 164))
    inset.bar(range(6), p.prob_pct, width=.72, color=[T]*4 + [R]*2)
    inset.axhline(0, color=M, lw=.45)
    inset.plot([3.5]*2, [0, 124], "--", color=R, lw=.6)
    for j, row in enumerate(p.itertuples()):
        lo = row.bin[1:].split(",")[0]
        label(inset, j, -25, lo, size=6.2)
        label(inset, j, row.prob_pct + 22, f"{row.prob_pct:.2f}" if j < 4 else f"{row.prob_pct:.1f}", size=6.2)
    label(inset, 1.37, 136, "下小时高位概率 (%)", B)
    label(inset, 1.37, 85, "分箱下界   τ = 0.8", R, 6.2)

    regular = csv("基准/test_metrics").set_index("model")
    gated = csv("基准/normal_only_policy").set_index("model")
    tr = csv("基准/test_transitions").pivot(index="model", columns="state", values="alerted")
    rows = [("persist", "持续值"), ("day", "昨日同刻"), ("A_17", "轻量回归"),
            ("rf", "随机森林"), ("gb4", "LightGBM")]
    b.set(xlim=(0, 100), ylim=(-.65, 6.25), xticks=[0, 25, 50, 75, 100],
          xlabel="预警名额占比 (%)   共 3,894 条", yticks=[])
    c.set(xlim=(-65, 641), ylim=(-.65, 6.25), xticks=[0, 200, 400, 600],
          xlabel="新发命中数（共 993 次）", yticks=[])
    b.spines["left"].set_visible(False)
    c.spines["left"].set_visible(False)
    for y, (key, name) in zip(range(4, -1, -1), rows):
        counts = tr.loc[key, ["persistent", "onset", "recovery", "stay_normal"]]
        assert sum(counts) == 3894
        start = 0
        for count, color in zip(counts, [B, R, red_soft, L]):
            width = count / 3894 * 100
            b.barh(y, width, left=start, height=.43, color=color)
            start += width
        label(b, 0, y+.47, name, ha="left")
        label(b, 100, y+.47, f"持续 {counts.persistent/3894:.1%}", B, ha="right")
        v, w = regular.loc[key, "hits"], gated.loc[key, "hits"]
        c.plot([v, w], [y, y], lw=1.2, color=L)
        for value, color in [(v, B), (w, R)]:
            c.plot(value, y, "o", ms=4, color=color)
            label(c, value, y+.45, str(value), color)
    for i, (text, color) in enumerate(zip(["持续高位", "新发命中", "高位恢复", "持续正常"], [B, R, red_soft, L])):
        x, y = 4 + 50*(i%2), 5.94 - .58*(i//2)
        b.plot(x, y, "s", color=color, ms=4)
        label(b, x+5, y, text, size=6.3, ha="left")
    for x, text, color in [(-25, "全域排序", B), (290, "前态门控", R)]:
        c.plot(x, 5.77, "o", color=color, ms=4)
        label(c, x+35, 5.77, text, size=6.5, ha="left")
    label(c, 285, 5.15, "模型顺序同左图", M)
    export(fig, "fig1_mismatch_mechanism")


def diagnostics():
    fig, (a, b, c) = layout(2.30, ["前态分层与预警名额错配", "漏检新发的日内排名", "邻区效应（控制自身状态与小时）"])
    strata = diag("val_strata").query("stratum=='prev_r'")
    miss = diag("val_hit_miss_summary").set_index("group").loc["miss"]
    x = np.arange(len(strata))
    for shift, key, color, s in [(-.19, "onset_share", B, "实际新发"), (.19, "alert_share", T, "模型预警")]:
        bars = a.bar(x+shift, strata[key]*100, .35, color=color, label=s)
        for j, bar in enumerate(bars):
            v = bar.get_height()
            label(a, j+shift-(.09 if j==3 and shift<0 else 0), v+(10 if shift < 0 and j==2 else 4.5),
                  f"{v:.1f}", size=5.7)
    a.set(ylim=(0, 100), yticks=range(0, 81, 20), ylabel="占比 (%)", xlabel="当前不可用率",
          xticks=x, xticklabels=strata.label)
    a.legend(ncol=2, loc="upper left")
    label(a, 1.05, 68, f"漏检中 {miss.frac_abrupt:.1%} 为低位突升", R)
    label(a, 1.12, 58, r"$r_{z,t}<0.6$，Δr ≥ 0.3", size=8)

    ranks = diag("val_miss_rank_buckets").iloc[1:]
    near, total = ranks.missed.iloc[:2].sum(), ranks.missed.sum()
    assert total == miss.n
    ticks = [f"{lo+1}–\n{hi}" for lo, hi in zip(ranks.rank_lo, ranks.rank_hi)]
    ticks[-1] = f">{ranks.rank_lo.iloc[-1]}"
    bars = b.bar(range(5), ranks.missed, width=.69, color=[R, T, L, L, L])
    b.bar_label(bars, fontsize=6.5, padding=1)
    b.set(ylim=(0, 303), yticks=range(0, 201, 50), ylabel="漏检次数",
          xticks=range(5), xticklabels=ticks, xlabel="日内排名（前 66 名预警）")
    b.tick_params(axis="x", labelsize=6.2)
    b.grid(axis="y")
    b.plot([-.31, -.31, 1.31, 1.31], [229, 240, 240, 229], color=R, lw=.75)
    label(b, 2, 288, f"67–264 名占 {near/total:.1%} ({near}/{total})", R)
    label(b, 2, 261, "相当于每日候选的前 4%")

    spatial = pd.concat([diag(k) for k in ["spatial_within_ols", "station_graph_ols"]])
    spatial = spatial.query("split=='val'").set_index(["feature", "graph"])
    c.set(xlim=(-3.2, 6.5), ylim=(-.6, 4.73), xticks=[-2, 0, 2, 4, 6],
          yticks=range(3, -1, -1), yticklabels=["滞后 1 h\n新发", "滞后 1 h\n变化", "滞后 1 h\n高位占比", "同期新发\n事前未知"],
          xlabel="每标准差系数（千分点，95% CI）")
    c.tick_params(axis="y", length=0, pad=4)
    c.get_yticklabels()[-1].set_color(R)
    c.spines["left"].set_visible(False)
    c.plot([0, 0], [-.55, 3.55], "--", lw=.65, color=M)
    for j, (graph, s, shape) in enumerate(zip(
            ["k4", "r5km", "station_2km", "station_4km"],
            ["质心近邻 4 区", "质心 5 km", "站点 2 km", "站点 4 km"], ["o", "s", "^", "D"])):
        for y, key in enumerate(["n_onset_concurrent", "n_high_1", "n_delta_1", "n_onset_1"]):
            row = spatial.loc[(key, graph)]
            coef = row.coef_per_sd * 1000
            ci = 1.96 * abs(coef / row.t_cluster)
            color = R if y == 0 else (C if j < 2 else M)
            c.errorbar(coef, y+.30-.2*j, xerr=ci, fmt=shape, color=color, ms=2.7,
                       lw=.65, label=s if y == 3 else None)
    c.legend(ncol=2, loc="upper center", columnspacing=.6, fontsize=6.2)
    export(fig, "fig2_error_spatial_diag")


def architecture():
    fig = plt.figure(figsize=(6.5, 2.40))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 468), ylim=(0, 173))
    ax.set_axis_off()

    def box(x, y, w, h, color, title, detail):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.5",
                                    ec=color, fc=mpl.colors.to_rgba(color, .05), lw=.7))
        label(ax, x+w/2, y+h/2+5.3, title, color, 8)
        label(ax, x+w/2, y+h/2-6, detail, ink, 6.6)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(
            arrowstyle="-|>", color=neutral_dark, lw=.75, shrinkA=1, shrinkB=1, mutation_scale=7))

    for x, title in [(74, "各路先平均三个种子的输出"), (210, "前态门控与分位转换"),
                     (322, "固定权重"), (422, "每日名单")]:
        label(ax, x, 163, title, ink, 7.8)
    for y, c, head, inputs, action, details, weight, w_note in [
        (117, B, "列表排序组", "局部序列、日历、分层先验", "门控后取分位", "训练时在小时内排序", "50%", "列表排序组"),
        (70, T, "卷积组", "序列、因果卷积、日历、扩展先验", "门控后取分位", "补充短时变化信息", "25%", "卷积组"),
        (23, violet, "四路基础预测", "高位、转移、卷积、历史先验", "各自门控并取分位", "再对四个分位等权平均", "25%", "每路 6.25%")]:
        box(4, y, 140, 36, c, head, inputs)
        box(161, y, 98, 36, c, action, details)
        box(276, y, 90, 36, c, weight, w_note)
        arrow(144, y+18, 161, y+18)
        arrow(259, y+18, 276, y+18)
        ax.plot([366, 376], [y+18, y+18], color=neutral_dark, lw=.7)
    ax.plot([376, 376], [41, 135], color=neutral_dark, lw=.7)
    arrow(376, 88, 388, 88)
    box(388, 70, 76, 36, R, "加权总分", "降序取前 66 条")
    label(ax, 234, 9, "各路对当前已高位的区域降分。分位按整个验证期或测试期分别计算，仅用于离线评估。", M, 7)
    export(fig, "fig3_architecture_interpretability")


def progression():
    fig = plt.figure(figsize=(6.5, 2.28))
    a = fig.add_axes([.162, .19, .295, .645])
    b = fig.add_axes([.565, .19, .407, .645])
    for x, key, title in [(.008, "a", "全量训练下的新发召回率"), (.513, "b", "与增强树基准的逐日命中差")]:
        fig.text(x, .928, key, fontsize=9.5, family="DejaVu Sans", weight="bold")
        fig.text(x+.032, .928, title, fontsize=8)
    trees = csv("基准/full_trees").set_index(["split", "model"])
    controls = pd.concat([trees, latest])
    keys = ["GB-H-gate", "GB-E", "GB-Eplus", "final_latest"]
    titles = ["高位树 + 门控", "直接新发树", "增强新发树", "本文神经集成"]
    y = np.arange(len(keys))[::-1]
    a.set(yticks=y, yticklabels=titles, xlim=(0, 82), ylim=(-.6, 3.9),
          xlabel="新发召回率 (%)", xticks=[0, 20, 40, 60, 80])
    for split, color, shift, name in [("val", T, .16, "12 月验证"), ("test", B, -.16, "1–2 月测试")]:
        values = controls.loc[split].loc[keys].onset_recall * 100
        a.barh(y+shift, values, height=.28, color=color, label=name)
        for pos, val in zip(y+shift, values):
            label(a, val+1.2, pos, f"{val:.2f}", color, ha="left")
    a.tick_params(axis="y", length=0, labelsize=7)
    a.get_yticklabels()[-1].set_color(R)
    a.grid(axis="x")
    a.legend(loc="upper center", ncol=2, bbox_to_anchor=(.49, 1.105))
    days = csv("ADR019/paired_days")
    diff = days.ADR019 - days["GB-Eplus"]
    assert diff.sum() == 13
    x = np.arange(len(days))
    b.set(xlim=(-1, len(x)), xticks=[0, 14, 31, 45, 58],
          xticklabels=["1/1", "1/15", "2/1", "2/15", "2/28"],
          xlabel="目标日期", ylabel="日命中差（次）")
    b.set_ylim(min(diff)-2, max(diff)+6)
    b.set_yticks(np.arange(-4, 13, 4))
    b.axhline(0, color=M, lw=.55)
    b.bar(x, diff, color=np.where(diff > 0, B, R), width=.86)
    b.axvline(30.5, color=M, lw=.6, ls="--")
    b.grid(axis="y")
    for start, end, month in [(0, 31, 1), (31, 59, 2)]:
        net = int(diff.iloc[start:end].sum())
        label(b, (start+end-1)/2, max(diff)+4.1, f"{month} 月合计 {net:+d} 次", B if net>0 else R, 7.5)
    export(fig, "fig4_progression_final_eval")


if __name__ == "__main__":
    mismatch()
    diagnostics()
    architecture()
    progression()

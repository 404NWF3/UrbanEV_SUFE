"""Generate the updated main mechanism/results figure for paper (2)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import Panel, DATA

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    p = Panel()
    v = pd.read_csv(DATA / "extra" / "volume.csv", index_col=0, parse_dates=True)[p.zones.astype(str)].to_numpy()
    d = pd.read_csv(DATA / "extra" / "duration.csv", index_col=0, parse_dates=True)[p.zones.astype(str)].to_numpy()
    st, r, cap = p.state, p.r, p.capacity
    test0 = p.time.get_loc("2023-01-01 00:00")
    prev = np.zeros_like(st)
    prev[1:] = st[:-1]
    normal_test = (np.arange(len(p.time))[:, None] >= test0) & (~st) & (~prev)
    # Per-zone normal baselines from test-period normal hours (smoothed trajectory ratios to these).
    base_d = np.array([d[normal_test[:, z], z].mean() / cap[z] for z in range(p.nz)])
    base_v = np.array([v[normal_test[:, z], z].mean() / cap[z] for z in range(p.nz)])
    base_d = np.where(base_d > 1e-6, base_d, np.median(base_d[base_d > 1e-6]))
    base_v = np.where(base_v > 1e-6, base_v, np.median(base_v[base_v > 1e-6]))
    # test-period new onsets
    events = [(j, z) for j in range(max(test0, 12), len(p.time))
              for z in np.where(st[j] & ~st[j - 1])[0]]
    offsets = np.arange(-12, 1)
    traj_r, traj_d, traj_v = [], [], []
    for off in offsets:
        arr = np.array([(r[j + off, z], d[j + off, z] / cap[z] / base_d[z],
                         v[j + off, z] / cap[z] / base_v[z]) for j, z in events])
        traj_r.append(arr[:, 0].mean())
        traj_d.append(arr[:, 1].mean())
        traj_v.append(arr[:, 2].mean())
    out = pd.DataFrame({"offset_h": offsets, "mean_r": traj_r,
                        "dur_vs_normal": traj_d, "vol_vs_normal": traj_v})
    (ROOT / "结果" / "tree_exp" / "v2_precursor_trajectory.csv").write_text(out.to_csv(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.05), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    col_r, col_d, col_v = "#1F6E64", "#B85C38", "#3C6E9F"
    ax.plot(offsets, traj_r, marker="o", ms=3.2, lw=1.6, color=col_r, label="当前不可用比例 $r$")
    ax.axhline(0.8, color=col_r, ls=":", lw=0.9)
    ax.axvline(0, color="0.45", ls="--", lw=0.8)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("相对新发时刻的偏移（小时）")
    ax.set_ylabel("占用率 $r$（左轴）", color=col_r)
    ax.tick_params(axis="y", colors=col_r)
    ax.grid(alpha=0.2)
    ax2 = ax.twinx()
    ax2.plot(offsets, traj_d, marker="s", ms=2.8, lw=1.4, color=col_d, label="充电时长 / 正常基线")
    ax2.plot(offsets, traj_v, marker="^", ms=2.8, lw=1.4, color=col_v, label="充电流量 / 正常基线")
    ax2.axhline(1.0, color="0.55", ls=":", lw=0.8)
    ax2.set_ylabel("相对本区正常小时均值（右轴）")
    ax2.set_ylim(0.85, 2.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4, frameon=False)
    ax.set_title("(a) 测试期 993 次新发前 12 小时：占用率与外部先兆负荷", fontsize=10)

    ax = axes[1]
    labels = ["原版\nFusion", "外部特征\n神经", "外部特征\n高位树", "最终实现\n0.70/0.30"]
    val = [472, 505, 536, 547]
    test = [639, 667, 689, 698]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, val, w, color="#9DB8C9", label="12 月验证命中 / 1,060")
    b2 = ax.bar(x + w / 2, test, w, color=col_r, label="测试命中 / 993")
    for xi, (a, b) in enumerate(zip(val, test)):
        ax.text(xi - w / 2, a + 8, str(a), ha="center", va="bottom", fontsize=8)
        ax.text(xi + w / 2, b + 8, str(b), ha="center", va="bottom", fontsize=8, fontweight="bold")
    recalls = [64.35, 67.17, 69.39, 70.29]
    for xi, rec in enumerate(recalls):
        ax.text(xi, max(val[xi], test[xi]) + 62, f"{rec:.2f}%", ha="center", fontsize=7.5, color=col_r)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 830)
    ax.set_ylabel("新发命中数（每日 66 条预算）")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", fontsize=7.6, frameon=False)
    ax.set_title("(b) 单一主线实现的验证/测试推进（标注为测试新发召回率）", fontsize=10)
    plt.tight_layout()
    out_pdf = ROOT / "图表" / "v2_mechanism_results.pdf"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(out.round(3).to_string(index=False))
    print("saved", out_pdf)


if __name__ == "__main__":
    main()

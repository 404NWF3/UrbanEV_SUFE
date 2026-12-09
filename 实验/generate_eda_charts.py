"""Generate six comprehensive, publication-grade EDA visualizations for UrbanEV."""
from pathlib import Path
from collections import defaultdict
import csv
import datetime as dt
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "数据"
OUT = ROOT / "结果"
ASSETS = ROOT / ".assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# Cohesive academic palette matching the main paper
TEAL = "#1F6E64"
TEAL_LIGHT = "#88B4AC"
GOLD = "#B85C38"
GOLD_LIGHT = "#E0A88E"
BLUE = "#3C6E9F"
BLUE_LIGHT = "#9CB8D4"
GRAY = "#5F6B67"
BG_TINT = "#F7F9F8"

mpl.rcParams.update({
    "font.family": ["Songti SC", "STIXGeneral"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Songti SC",
    "mathtext.it": "STIXGeneral:italic",
    "mathtext.bf": "Songti SC:bold",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.unicode_minus": False,
    "axes.edgecolor": "#4B504E",
    "axes.linewidth": 0.7,
    "xtick.color": "#252A28",
    "ytick.color": "#252A28",
    "text.color": "#1E2220",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#D5DBD8",
    "legend.fontsize": 8.6,
    "savefig.facecolor": "white",
    "savefig.dpi": 220,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#DCE2DF", linewidth=0.55, linestyle="-")
        ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=3.2, width=0.65, pad=3)


def load_all():
    stations = []
    by_taz = defaultdict(list)
    with open(DATA / "inf.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            s = {
                "id": int(row["station_id"]),
                "lon": float(row["longitude"]),
                "lat": float(row["latitude"]),
                "cap": float(row["charge_count"]),
                "taz": int(row["TAZID"]),
                "area": float(row["area"]),
            }
            stations.append(s)
            by_taz[s["taz"]].append(s)

    with open(DATA / "occupancy.csv", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        col_zones = [int(c) for c in header[1:]]
        order = sorted(range(len(col_zones)), key=lambda i: col_zones[i])
        zones = np.array([col_zones[i] for i in order], dtype=int)
        caps = np.array([sum(s["cap"] for s in by_taz[z]) for z in zones], dtype=np.float64)
        n_st = np.array([len(by_taz[z]) for z in zones], dtype=int)
        # Capacity-weighted zone centroids
        lons = np.array([
            sum(s["lon"] * s["cap"] for s in by_taz[z]) / sum(s["cap"] for s in by_taz[z])
            for z in zones
        ])
        lats = np.array([
            sum(s["lat"] * s["cap"] for s in by_taz[z]) / sum(s["cap"] for s in by_taz[z])
            for z in zones
        ])
        times = []
        occ_rows = []
        for row in reader:
            times.append(dt.datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S"))
            occ_rows.append([float(row[1 + i]) for i in order])

    occ = np.array(occ_rows, dtype=np.float64)
    r = occ / caps[None, :]
    state = r >= 0.8
    # Scorable starts at index 168 (2022-09-08 00:00)
    idx_val = times.index(dt.datetime(2022, 12, 1, 0, 0))
    idx_test = times.index(dt.datetime(2023, 1, 1, 0, 0))
    return dict(
        stations=stations, by_taz=by_taz, zones=zones, caps=caps, n_st=n_st,
        lons=lons, lats=lats, times=times, occ=occ, r=r, state=state,
        idx_val=idx_val, idx_test=idx_test,
    )


def fig1_distribution_and_capacity(d):
    r = d["r"]
    r_sc = d["r"][168:]
    st_sc = d["state"][168:]
    on_sc = d["state"][168:] & (~d["state"][167:-1])
    caps = d["caps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.975, bottom=0.15, top=0.86, wspace=0.27)

    # (a) Histogram of unavailability ratio r_{z,t}
    bins = np.linspace(0, 1.0, 51)
    counts, edges = np.histogram(r.ravel(), bins=bins)
    pct = counts / r.size * 100.0
    centers = 0.5 * (edges[:-1] + edges[1:])
    colors = [GOLD if c >= 0.8 else TEAL for c in centers]
    ax1.bar(centers, pct, width=0.0185, color=colors, edgecolor="white", linewidth=0.35, alpha=0.9)
    ax1.axvspan(0.8, 1.01, color=GOLD, alpha=0.09, zorder=0)
    ax1.axvline(0.8, color=GOLD, linestyle="--", linewidth=1.3)
    med = float(np.median(r))
    p95 = float(np.quantile(r, 0.95))
    ax1.axvline(med, color=BLUE, linestyle=":", linewidth=1.2)
    ax1.axvline(p95, color=GRAY, linestyle=":", linewidth=1.1)

    ax1.annotate(f"中位数\n{med:.3f}", xy=(med, pct.max() * 0.92), xytext=(med + 0.06, pct.max() * 0.88),
                 fontsize=8.3, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax1.annotate(f"P95 = {p95:.3f}", xy=(p95, pct.max() * 0.42), xytext=(p95 - 0.17, pct.max() * 0.56),
                 fontsize=8.3, color=GRAY, arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8))
    ax1.annotate("高不可用尾区\n($r \\geq 0.8$, 占 1.71%)", xy=(0.86, 0.55), xytext=(0.815, pct.max() * 0.44),
                 fontsize=8.2, fontweight="bold", color=GOLD,
                 arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.9))
    ax1.text(0.015, pct[0] + 0.18, "零值\n2.7%", fontsize=7.6, color=GRAY, ha="center")
    ax1.text(0.98, pct[-1] + 0.25, "满载\n0.74%", fontsize=7.6, color=GOLD, ha="center")

    ax1.set_xlim(-0.02, 1.03)
    ax1.set_ylim(0, pct.max() * 1.15)
    ax1.set_xlabel("区域小时不可用比例 $r_{z,t}$")
    ax1.set_ylabel("样本占比（%）")
    ax1.set_title("(a) 不可用比例整体分布（1,194,600 区域小时）", pad=8)
    style_ax(ax1)

    # (b) Capacity buckets vs High rate & Onset rate
    cap_bins = [
        ("≤15 桩", 0, 15),
        ("16–25", 16, 25),
        ("26–40", 26, 40),
        ("41–60", 41, 60),
        ("61–100", 61, 100),
        (">100 桩", 101, 1000),
    ]
    labels, high_rates, onset_rates, zone_counts = [], [], [], []
    cap_stats = []
    for lbl, lo, hi in cap_bins:
        mask = (caps >= lo) & (caps <= hi)
        hr = st_sc[:, mask].mean() * 100.0
        orr = on_sc[:, mask].mean() * 100.0
        nz = int(mask.sum())
        labels.append(f"{lbl}\n({nz}区)")
        high_rates.append(hr)
        onset_rates.append(orr)
        zone_counts.append(nz)
        cap_stats.append((lbl, nz, round(hr, 2), round(orr, 2)))

    x = np.arange(len(labels))
    w = 0.37
    b1 = ax2.bar(x - w / 2, high_rates, width=w, color=TEAL, label="高不可用率 ($r \\geq 0.8$)")
    b2 = ax2.bar(x + w / 2, onset_rates, width=w, color=GOLD, label="新发事件率 ($0 \\to 1$)")
    for bar, val in zip(b1, high_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.6, color=TEAL)
    for bar, val in zip(b2, onset_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.6, color=GOLD)

    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, max(high_rates) * 1.24)
    ax2.set_xlabel("区域总充电桩容量区间（括号内为区域数）")
    ax2.set_ylabel("发生频率（%）")
    ax2.set_title("(b) 区域容量规模与高不可用/新发风险的关系", pad=8)
    ax2.legend(loc="upper right")
    style_ax(ax2)

    fig.savefig(ASSETS / "eda_01_distribution_capacity.png")
    plt.close(fig)
    return cap_stats


def fig2_temporal_rhythm(d):
    r = d["r"]
    st = d["state"]
    times = d["times"]
    on_sc = st[168:] & (~st[167:-1])
    t_sc = times[168:]

    # (a) Weekday x Hour onset rate (%) heatmap
    heat_on = np.zeros((7, 24))
    heat_cnt = np.zeros((7, 24))
    for k, ts in enumerate(t_sc):
        wd = ts.weekday()
        hr = ts.hour
        heat_on[wd, hr] += on_sc[k].sum()
        heat_cnt[wd, hr] += on_sc.shape[1]
    heat_pct = heat_on / heat_cnt * 100.0

    # (b) Daily citywide mean r and high-state %
    n_days = len(times) // 24
    daily_mean = r.reshape(n_days, 24, -1).mean(axis=(1, 2))
    daily_high = st.reshape(n_days, 24, -1).mean(axis=(1, 2)) * 100.0
    day_dates = [times[i * 24] for i in range(n_days)]
    x_days = np.arange(n_days)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35), gridspec_kw={"width_ratios": [1.02, 1.15]})
    fig.subplots_adjust(left=0.062, right=0.935, bottom=0.16, top=0.86, wspace=0.25)

    cmap = LinearSegmentedColormap.from_list("urbanev", ["#F5F7F6", "#9FC5BC", "#3C8D82", "#D0744C", "#8E2E14"])
    im = ax1.imshow(heat_pct, aspect="auto", cmap=cmap, interpolation="nearest")
    ax1.set_xticks(np.arange(0, 24, 2))
    ax1.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)], fontsize=8.2)
    ax1.set_yticks(np.arange(7))
    ax1.set_yticklabels(["周一", "周二", "周三", "周四", "周五", "周六", "周日"], fontsize=8.8)
    ax1.set_xlabel("目标整点（小时）")
    ax1.set_title("(a) 星期 × 小时新发事件率热力图（%）", pad=8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.025)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("新发率（%）", fontsize=8.5)
    # Highlight midnight valley-tariff surge box
    ax1.add_patch(plt.Rectangle((-0.5, -0.5), 2.0, 7.0, fill=False, edgecolor="#1A1A1A", lw=1.1, ls="--"))
    ax1.text(1.8, 0.35, "00–01时\n谷电高峰", fontsize=7.8, color="#1A1A1A",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888", alpha=0.88))

    # (b) Daily timeline
    ax2_r = ax2.twinx()
    l1, = ax2.plot(x_days, daily_mean, color=TEAL, linewidth=1.3, label="全市日均不可用率（左轴）")
    ax2.fill_between(x_days, daily_mean, 0.12, color=TEAL, alpha=0.08)
    l2, = ax2_r.plot(x_days, daily_high, color=GOLD, linewidth=1.1, alpha=0.9, label="高不可用单元占比（右轴）")

    # Split vertical lines
    val_day = (dt.datetime(2022, 12, 1) - day_dates[0]).days
    test_day = (dt.datetime(2023, 1, 1) - day_dates[0]).days
    cny_start = (dt.datetime(2023, 1, 21) - day_dates[0]).days
    cny_end = (dt.datetime(2023, 1, 27) - day_dates[0]).days
    peak_day = int(np.argmax(daily_high))

    for d_idx, txt in ((val_day, "验证起\n12/01"), (test_day, "测试起\n01/01")):
        ax2.axvline(d_idx, color="#333333", linestyle="--", linewidth=0.95)
        ax2.text(d_idx + 1.5, 0.343, txt, fontsize=7.6, color="#333333", va="top")

    ax2.axvspan(cny_start, cny_end, color=BLUE, alpha=0.14)
    ax2.annotate("春节假期\n(01/21–27)", xy=(cny_start + 3, daily_mean[cny_start]), xytext=(cny_start - 26, 0.145),
                 fontsize=7.7, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax2_r.annotate(f"12/09 尖峰\n({daily_high[peak_day]:.1f}%)", xy=(peak_day, daily_high[peak_day]),
                   xytext=(peak_day + 5, 4.85), fontsize=7.8, color=GOLD, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.85))

    month_ticks = [i for i, d0 in enumerate(day_dates) if d0.day == 1]
    month_labels = [day_dates[i].strftime("%y/%m") for i in month_ticks]
    ax2.set_xticks(month_ticks, month_labels)
    ax2.set_xlim(0, n_days - 1)
    ax2.set_ylim(0.12, 0.36)
    ax2_r.set_ylim(0, 6.8)
    ax2.set_xlabel("日期（2022 年 9 月—2023 年 2 月）")
    ax2.set_ylabel("全市日均不可用比例", color=TEAL)
    ax2_r.set_ylabel("高不可用单元占比（%）", color=GOLD)
    ax2.set_title("(b) 全期逐日负荷演化、训练/验证/测试划分与异常波动", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2.grid(axis="y", color="#DCE2DF", linewidth=0.55)
    ax2.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper left", fontsize=8.0)

    fig.savefig(ASSETS / "eda_02_temporal_rhythm.png")
    plt.close(fig)
    return dict(
        peak_hour=int(np.argmax(heat_pct.mean(axis=0))),
        peak_hour_onset_pct=round(float(heat_pct.mean(axis=0).max()), 2),
        peak_cell_wd=int(np.unravel_index(np.argmax(heat_pct), heat_pct.shape)[0]),
        peak_cell_hr=int(np.unravel_index(np.argmax(heat_pct), heat_pct.shape)[1]),
        peak_cell_pct=round(float(heat_pct.max()), 2),
    )


def fig3_spatial_concentration(d):
    lons, lats, caps, zones = d["lons"], d["lats"], d["caps"], d["zones"]
    st_sc = d["state"][168:]
    on_sc = d["state"][168:] & (~d["state"][167:-1])
    z_pos = st_sc.sum(axis=0)
    z_on = on_sc.sum(axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.45), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.972, bottom=0.15, top=0.86, wspace=0.26)

    # (a) Geographic scatter of Shenzhen 275 TAZ zones
    zero_mask = z_on == 0
    pos_mask = z_on > 0
    sizes_zero = 12 + np.sqrt(caps[zero_mask]) * 2.4
    sizes_pos = 18 + np.sqrt(caps[pos_mask]) * 2.8

    ax1.scatter(lons[zero_mask], lats[zero_mask], s=sizes_zero, color="#C8D0CD",
                edgecolors="#8D9894", linewidths=0.4, alpha=0.65, label="无新发区域（154 区）")
    cmap = LinearSegmentedColormap.from_list("risk", ["#F4D399", "#D97B43", "#9E2A1C"])
    sc = ax1.scatter(lons[pos_mask], lats[pos_mask], s=sizes_pos, c=z_on[pos_mask],
                     cmap=cmap, edgecolors="#402018", linewidths=0.55, alpha=0.92, zorder=4,
                     label="发生过新发区域（121 区）")
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.042, pad=0.02)
    cbar.set_label("全期新发事件次数", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    # Annotate top 5 onset zones with clean offsets
    top5 = np.argsort(z_on)[::-1][:5]
    offsets = [(10, 12), (-22, 22), (10, -16), (-50, -14), (10, 4)]
    for idx, (dx, dy) in zip(top5, offsets):
        ax1.annotate(f"TAZ {zones[idx]} ({z_on[idx]}次)",
                     xy=(lons[idx], lats[idx]), xytext=(dx, dy),
                     textcoords="offset points", fontsize=7.6, color="#6A1B0E", fontweight="bold",
                     zorder=10,
                     arrowprops=dict(arrowstyle="-", color="#6A1B0E", lw=0.65),
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D5A695", alpha=0.92))

    ax1.set_xlabel("经度（°E）")
    ax1.set_ylabel("纬度（°N）")
    ax1.set_title("(a) 深圳 275 个交通区域空间分布与新发热区（点大小∝桩量）", pad=8)
    ax1.legend(loc="lower left", fontsize=8.0)
    style_ax(ax1, grid_axis="both")

    # (b) Lorenz / Pareto cumulative concentration curve
    pct_zones = np.arange(0, len(zones) + 1) / len(zones) * 100.0
    cum_on = np.r_[0.0, np.cumsum(np.sort(z_on)[::-1]) / z_on.sum() * 100.0]
    cum_pos = np.r_[0.0, np.cumsum(np.sort(z_pos)[::-1]) / z_pos.sum() * 100.0]

    ax2.plot(pct_zones, cum_on, color=GOLD, linewidth=2.0, label="新发事件累计占比")
    ax2.plot(pct_zones, cum_pos, color=TEAL, linewidth=1.8, linestyle="--", label="高不可用小时累计占比")
    ax2.plot([0, 100], [0, 100], color="#A0A8A5", linestyle=":", linewidth=1.0, label="均匀分布参照线")

    # Mark Top 10 (3.6%) and Top 20 (7.3%) and 121 (44.0%)
    for k, dy_txt in ((10, -16), (20, -2)):
        px = k / len(zones) * 100.0
        py = cum_on[k]
        ax2.scatter([px], [py], color=GOLD, s=34, zorder=5)
        ax2.annotate(f"前 {k} 区 ({px:.1f}%)\n占 {py:.1f}% 新发",
                     xy=(px, py), xytext=(px + 11, py + dy_txt),
                     fontsize=8.1, color=GOLD, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.8))

    nz_pos = int((z_on > 0).sum())
    px_all = nz_pos / len(zones) * 100.0
    ax2.axvline(px_all, color=GRAY, linestyle=":", linewidth=0.9)
    ax2.text(px_all + 2.0, 26, f"其余 {len(zones)-nz_pos} 区\n(56.0%) 全期零新发",
             fontsize=8.1, color=GRAY)

    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("按风险降序排列的交通区域累计占比（%）")
    ax2.set_ylabel("事件累计占比（%）")
    ax2.set_title("(b) 空间极端集中度（帕累托曲线）", pad=8)
    ax2.legend(loc="lower right", fontsize=8.3)
    style_ax(ax2, grid_axis="both")

    fig.savefig(ASSETS / "eda_03_spatial_concentration.png")
    plt.close(fig)


def fig4_autocorr_and_cliff(d):
    # Read already computed exact full ACF & level transition CSVs
    acf_tr, acf_te, lags = [], [], []
    with open(OUT / "autocorrelation_full.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                lags.append(int(row["lag"]))
                acf_tr.append(float(row["correlation"]))
            else:
                acf_te.append(float(row["correlation"]))

    bins_lbl, prob_tr, prob_te = [], [], []
    with open(OUT / "transition_by_level.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                bins_lbl.append(row["bin"])
                prob_tr.append(float(row["prob_pct"]))
            else:
                prob_te.append(float(row["prob_pct"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.35), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.975, bottom=0.15, top=0.86, wspace=0.25)

    ax1.plot(lags, acf_te, color=TEAL, linewidth=1.7, label="测试期（2023 年 1—2 月）")
    ax1.plot(lags, acf_tr, color=GOLD, linewidth=1.4, linestyle="--", label="训练期（2022 年 9—11 月）")
    for k in (24, 48, 72, 96, 120, 144, 168):
        ax1.axvline(k, color="#DCE2DF", linestyle=":", linewidth=0.75, zorder=0)
    for k, dx, dy in ((1, 5, 0.01), (24, 6, 0.02), (168, -28, 0.045)):
        val = acf_te[k - 1]
        ax1.scatter([k], [val], color=TEAL, s=26, zorder=5)
        ax1.text(k + dx, val + dy, f"{val:.3f} ({k}h)", fontsize=8.2, color=TEAL, fontweight="bold")

    ax1.set_xticks([1, 24, 48, 72, 96, 120, 144, 168])
    ax1.set_xlim(0, 173)
    ax1.set_ylim(0.38, 1.03)
    ax1.set_xlabel("时间滞后阶数 $k$（小时）")
    ax1.set_ylabel("合并皮尔逊自相关系数 $\\rho(k)$")
    ax1.set_title("(a) 1—168 小时自相关函数：强惯性与日周期共振", pad=8)
    ax1.legend(loc="lower right")
    style_ax(ax1)

    x = np.arange(len(bins_lbl))
    w = 0.37
    b1 = ax2.bar(x - w / 2, prob_tr, width=w, color=GOLD_LIGHT, edgecolor=GOLD, linewidth=0.7, label="训练期")
    b2 = ax2.bar(x + w / 2, prob_te, width=w, color=TEAL, edgecolor="#144A43", linewidth=0.7, label="测试期")
    ax2.axvline(3.5, color="#333333", linestyle="--", linewidth=1.2)
    ax2.axvspan(3.5, 5.7, color=GOLD, alpha=0.07, zorder=0)
    ax2.text(3.32, 97, "新发区 ($S_t=0$)", ha="right", fontsize=8.4, color=GRAY, fontweight="bold")
    ax2.text(3.68, 97, "持续高位区 ($S_t=1$)", ha="left", fontsize=8.4, color=GOLD, fontweight="bold")

    for i in (0, 1, 2, 3, 4, 5):
        v = prob_te[i]
        ax2.text(x[i] + w / 2, v + 1.5, f"{v:.1f}%" if v >= 1 else f"{v:.2f}%",
                 ha="center", va="bottom", fontsize=7.6, color=TEAL, fontweight="bold")

    ax2.set_xticks(x, bins_lbl)
    ax2.set_xlim(-0.55, 5.65)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("当前不可用比例 $r_{z,t}$ 分箱")
    ax2.set_ylabel("下一小时高不可用概率 $P(S_{z,t+1}=1 \\mid r_{z,t})$（%）")
    ax2.set_title("(b) 阈值 $\\tau=0.8$ 两侧的十倍概率断层", pad=8)
    ax2.legend(loc="upper left")
    style_ax(ax2)

    fig.savefig(ASSETS / "eda_04_autocorr_persistence.png")
    plt.close(fig)


def fig5_onset_dynamics_and_lockups(d):
    r = d["r"]
    st = d["state"]
    by_taz = d["by_taz"]
    on_sc = st[168:] & (~st[167:-1])
    prev_r = r[167:-1][on_sc]
    deltas = (r[168:] - r[167:-1])[on_sc]

    with open(OUT / "episodes.csv", encoding="utf-8-sig") as f:
        eps = list(csv.DictReader(f))
    eps_sorted = sorted(eps, key=lambda x: int(x["length"]), reverse=True)[:8]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.05, 1.12]})
    fig.subplots_adjust(left=0.068, right=0.965, bottom=0.15, top=0.86, wspace=0.32)

    # (a) Distribution of 1-hour onset jump magnitude delta_r = r_{t+1} - r_t
    bins = np.linspace(0, 1.0, 26)
    counts, edges = np.histogram(deltas, bins=bins)
    pct = counts / deltas.size * 100.0
    centers = 0.5 * (edges[:-1] + edges[1:])
    cols = [GOLD if c >= 0.3 else TEAL_LIGHT for c in centers]
    ax1.bar(centers, pct, width=0.036, color=cols, edgecolor="white", linewidth=0.45)
    med_d = float(np.median(deltas))
    ax1.axvline(med_d, color="#1F2422", linestyle="--", linewidth=1.2)
    ax1.axvline(0.3, color=GOLD, linestyle=":", linewidth=1.1)
    ax1.text(med_d + 0.025, pct.max() * 0.94, f"中位单小时跃升\n$\\Delta r = +{med_d:.3f}$",
             fontsize=8.4, color="#1F2422", fontweight="bold", va="top")
    ax1.text(0.56, pct.max() * 0.62, "57.7% 的新发事件\n单小时跃升 $\\geq 0.30$\n(41.1% 起点 $r_t < 0.5$)",
             fontsize=8.2, color=GOLD,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7F4", ec=GOLD_LIGHT))

    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, pct.max() * 1.16)
    ax1.set_xlabel("新发事件单小时跃升幅度 $\\Delta r = r_{z,t+1} - r_{z,t}$")
    ax1.set_ylabel("占全部新发事件比例（%）")
    ax1.set_title("(a) 首次越线的“陡升”特性（共 5,401 次可评分新发）", pad=8)
    style_ax(ax1)

    # (b) Top 8 ultra-long lockup episodes (all 1-station small zones!)
    lbls, lens, bar_cols = [], [], []
    for e in eps_sorted[::-1]:
        z = int(e["zone"])
        cap = int(sum(s["cap"] for s in by_taz[z]))
        nst = len(by_taz[z])
        start_short = e["start"][2:10]
        lbls.append(f"TAZ {z} ({cap}桩/{nst}站)\n起于 {start_short}")
        lens.append(int(e["length"]))
        bar_cols.append(GOLD if start_short >= "23-" else TEAL)

    y = np.arange(len(lbls))
    bars = ax2.barh(y, lens, height=0.64, color=bar_cols, alpha=0.9)
    for bar, val in zip(bars, lens):
        ax2.text(val + 16, bar.get_y() + bar.get_height() / 2,
                 f"{val}h ({val / 24:.1f}天)", va="center", fontsize=8.0, color="#252A28")

    ax2.set_yticks(y, lbls, fontsize=8.0)
    ax2.set_xlim(0, max(lens) * 1.28)
    ax2.set_xlabel("连续高不可用持续时长（小时）")
    ax2.set_title("(b) 全期最长 8 段持续高位事件（全部为单站点小容量区）", pad=8)
    # Custom legend for period color
    from matplotlib.patches import Patch
    ax2.legend(handles=[
        Patch(facecolor=TEAL, label="2022 年起（训练/验证期）"),
        Patch(facecolor=GOLD, label="2023 年起（测试期）"),
    ], loc="lower right", fontsize=8.0)
    style_ax(ax2, grid_axis="x")

    fig.savefig(ASSETS / "eda_05_onset_dynamics.png")
    plt.close(fig)


def fig6_regime_shift(d):
    r = d["r"]
    st = d["state"]
    times = d["times"]
    # Monthly breakdown of persistent (1->1) vs onset (0->1) for scorable samples (t >= 168)
    months = ["2022-09", "2022-10", "2022-11", "2022-12", "2023-01", "2023-02"]
    m_pers_pct, m_on_pct, m_pers_share = [], [], []
    for m in months:
        idxs = [j for j in range(168, len(times)) if times[j].strftime("%Y-%m") == m]
        cur = st[idxs]
        prv = st[[j - 1 for j in idxs]]
        pers = (cur & prv).sum()
        ons = (cur & (~prv)).sum()
        tot = cur.size
        m_pers_pct.append(pers / tot * 100.0)
        m_on_pct.append(ons / tot * 100.0)
        m_pers_share.append(pers / (pers + ons) * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.35), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.972, bottom=0.15, top=0.86, wspace=0.26)

    # (a) Stacked bar of persistent high vs onset rate by month
    x = np.arange(len(months))
    ax1.bar(x, m_pers_pct, width=0.58, color=TEAL, label="持续高位 ($1 \\to 1$)")
    ax1.bar(x, m_on_pct, bottom=m_pers_pct, width=0.58, color=GOLD, label="新发事件 ($0 \\to 1$)")
    for i, (p, o, s) in enumerate(zip(m_pers_pct, m_on_pct, m_pers_share)):
        ax1.text(i, p + o + 0.05, f"持续占\n{s:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#252A28", fontweight="bold")
    ax1.axvline(2.5, color="#444", ls="--", lw=0.9)
    ax1.axvline(3.5, color="#444", ls="--", lw=0.9)
    ax1.text(1.0, 2.27, "训练期", ha="center", fontsize=8.5, color=GRAY)
    ax1.text(3.0, 2.27, "验证", ha="center", fontsize=8.5, color=GRAY)
    ax1.text(4.5, 2.27, "测试期", ha="center", fontsize=8.5, color=GOLD, fontweight="bold")

    ax1.set_xticks(x, ["22/09*", "22/10", "22/11", "22/12", "23/01", "23/02"])
    ax1.set_ylim(0, 2.45)
    ax1.set_xlabel("目标月份（*9 月从 8 日起算）")
    ax1.set_ylabel("占全部区域小时比例（%）")
    ax1.set_title("(a) 总体阳性率平稳背后的结构剧变：持续高位挤占加剧", pad=8)
    ax1.legend(loc="lower left", fontsize=8.2)
    style_ax(ax1)

    # (b) Split-level structural comparison (Train vs Val vs Test)
    splits = ["训练期\n(9–11月)", "验证期\n(12月)", "测试期\n(1–2月)"]
    # From split_eda.csv verified values
    split_eda = {}
    with open(OUT / "split_eda.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            split_eda[row["split"]] = row
    pers_in_pos = [
        float(split_eda[k]["persistent"]) / float(split_eda[k]["positive"]) * 100.0
        for k in ("train", "val", "test")
    ]
    stay_high_prob = [
        float(split_eda[k]["persistent"]) / (float(split_eda[k]["persistent"]) + float(split_eda[k]["recovery"])) * 100.0
        for k in ("train", "val", "test")
    ]
    # Lag-1 and Lag-24 autocorrelation * 100
    acf1, acf24 = {}, {}
    with open(OUT / "autocorrelation.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if int(row["lag"]) == 1:
                acf1[row["split"]] = float(row["correlation"]) * 100.0
            elif int(row["lag"]) == 24:
                acf24[row["split"]] = float(row["correlation"]) * 100.0
    acf1_vals = [acf1[k] for k in ("train", "val", "test")]
    acf24_vals = [acf24[k] for k in ("train", "val", "test")]

    x2 = np.arange(3)
    w = 0.25
    b1 = ax2.bar(x2 - w, pers_in_pos, width=w, color=TEAL, label="持续高位占全部阳性 (%)")
    b2 = ax2.bar(x2, acf24_vals, width=w, color=GOLD, label="24h 周期自相关 $\\rho(24)\\times 100$")
    b3 = ax2.bar(x2 + w, acf1_vals, width=w, color=BLUE, label="1h 短时自相关 $\\rho(1)\\times 100$")
    for bars, col in ((b1, TEAL), (b2, GOLD), (b3, BLUE)):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")

    ax2.set_xticks(x2, splits)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("百分比 / 指标值")
    ax2.set_title("(b) 三阶段核心时序粘滞指标跨期漂移", pad=8)
    ax2.legend(loc="upper left", fontsize=7.9, ncol=1)
    style_ax(ax2)

    fig.savefig(ASSETS / "eda_06_regime_shift.png")
    plt.close(fig)
    return dict(months=months, m_pers_pct=[round(x, 2) for x in m_pers_pct],
                m_on_pct=[round(x, 2) for x in m_on_pct], m_pers_share=[round(x, 1) for x in m_pers_share])


def main():
    d = load_all()
    s1 = fig1_distribution_and_capacity(d)
    s2 = fig2_temporal_rhythm(d)
    fig3_spatial_concentration(d)
    fig4_autocorr_and_cliff(d)
    fig5_onset_dynamics_and_lockups(d)
    s6 = fig6_regime_shift(d)
    print(json.dumps({"cap_bins": s1, "temporal": s2, "monthly_shift": s6}, ensure_ascii=False, indent=2))
    print("Generated all 6 PNGs in", ASSETS)


if __name__ == "__main__":
    main()

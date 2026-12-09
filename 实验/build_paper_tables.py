"""Generate strictly aligned, 3-seed-verified LaTeX table macros from CSV results."""
from pathlib import Path
import csv
import json
import statistics

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "结果"
FIG = ROOT / "图表"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(val):
    return float(val) if val not in ("", None) else None


def fmt_int(n):
    return f"{int(round(n)):,}"


def fmt_dec(x, k=3):
    return f"{x:.{k}f}" if x is not None else r"\textemdash"


def fmt_pct(x, k=2):
    return f"{x * 100:.{k}f}" if x is not None else r"\textemdash"


def make_macro(name, rows, space_before=()):
    lines = []
    for idx, row in enumerate(rows):
        if idx in space_before:
            lines.append(r"\addlinespace[2.5pt]")
        lines.append(" & ".join(map(str, row)) + r" \\")
    return f"\\newcommand{{\\{name}}}{{%\n" + "\n".join(lines) + "\n}"


def main():
    macros = []

    # 1. Split EDA
    eda = {r["split"]: r for r in read_csv(OUT / "split_eda.csv")}
    split_rows = []
    for key, label in (("train", "训练"), ("val", "验证"), ("test", "测试")):
        r = eda[key]
        split_rows.append([
            label,
            fmt_int(float(r["n"])),
            fmt_dec(fnum(r["median"]), 3),
            fmt_dec(fnum(r["p95"]), 3),
            fmt_dec(fnum(r["positive_pct"]), 2),
            fmt_int(float(r["stay_normal"])),
            fmt_int(float(r["persistent"])),
            fmt_int(float(r["onset"])),
            fmt_int(float(r["recovery"])),
        ])
    macros.append(make_macro("SplitRows", split_rows))

    # Load 65k test metrics, normal-only policy, frontier test metrics, timer json
    tm = {r["model"]: r for r in read_csv(OUT / "test_metrics.csv")}
    norm = {r["model"]: r for r in read_csv(OUT / "normal_only_policy.csv")}
    frontier_raw = read_csv(OUT / "frontier_test_metrics.csv")
    frontier_by_model = {}
    for r in frontier_raw:
        frontier_by_model.setdefault(r["model"], []).append(r)
    timer = json.loads((OUT / "timer_zeroshot" / "run.json").read_text(encoding="utf-8"))
    timer_m = timer["test"]

    # 2. Controlled 65k Benchmark Table (STRICTLY aligned 65,536 training set + zero-param + Timer ref)
    def row_from_tm(key, label, inp):
        r = tm[key]
        return [
            label,
            inp,
            fmt_dec(fnum(r["ap"]), 3),
            fmt_dec(fnum(r["onset_ap"]), 3),
            fmt_pct(fnum(r["precision"]), 2),
            f"{fmt_int(float(r['hits']))}",
            fmt_pct(fnum(r["onset_recall"]), 2),
            fmt_dec(fnum(r["rmse"]), 4),
        ]

    def row_from_3seeds(rows_list, label, inp):
        ap = statistics.mean(fnum(r["ap"]) for r in rows_list)
        oap = statistics.mean(fnum(r["onset_ap"]) for r in rows_list)
        prec = statistics.mean(fnum(r["precision"]) for r in rows_list)
        hits_list = [int(float(r["hits"])) for r in rows_list]
        hits_mean = statistics.mean(hits_list)
        orec = statistics.mean(fnum(r["onset_recall"]) for r in rows_list)
        rmse_vals = [fnum(r["rmse"]) for r in rows_list if fnum(r["rmse"]) is not None]
        rmse = statistics.mean(rmse_vals) if rmse_vals else None
        hits_str = f"{hits_mean:.1f} ({min(hits_list)}--{max(hits_list)})"
        return [
            label,
            inp,
            fmt_dec(ap, 3),
            fmt_dec(oap, 3),
            fmt_pct(prec, 2),
            hits_str,
            fmt_pct(orec, 2),
            fmt_dec(rmse, 4),
        ]

    bench_rows = [
        # Parameter-free baselines
        row_from_tm("persist", "持续值基线", "当前值"),
        row_from_tm("day", "昨日同刻", "24h 滞后"),
        row_from_tm("week", "上周同刻", "168h 滞后"),
        # Classical tabular (65,536 rows)
        row_from_tm("lrhist", r"Logistic $L_2$", "历史 H"),
        row_from_tm("lrl1", r"Logistic $L_1$", "全特征"),
        row_from_tm("lrl2", r"Logistic $L_2$", "全特征"),
        row_from_tm("rf", "随机森林", "全特征"),
        row_from_tm("gb1", "LightGBM", "历史 H"),
        row_from_tm("gb4", "LightGBM", "全特征"),
        # Deep forecasting baselines (65,536 rows)
        row_from_3seeds(frontier_by_model["DLinear"], "DLinear", "168h 窗口"),
        row_from_3seeds(frontier_by_model["Informer"], "Informer", "168h 窗口"),
        row_from_3seeds(frontier_by_model["PatchTST"], "标准 PatchTST", "168h 窗口"),
        row_from_3seeds(frontier_by_model["TimeMixer"], "TimeMixer", "168h 窗口"),
        row_from_3seeds(frontier_by_model["iTransformer-1"], "iTransformer（单区）", "168h 窗口"),
        row_from_3seeds(frontier_by_model["iTransformer-275"], "iTransformer（跨区）", "275 区 168h"),
        row_from_tm("X_17", r"xPatch$^\dagger$", "168h 窗口"),
        row_from_3seeds([tm["A_17"], tm["A_29"], tm["A_43"]], "轻量 PatchTST（回归）", "168h 窗口"),
        # External zero-shot foundation model
        [
            r"Timer$^\ddagger$（零样本）",
            "672h 窗口",
            fmt_dec(float(timer_m["ap"]), 3),
            fmt_dec(float(timer_m["onset_ap"]), 3),
            fmt_pct(float(timer_m["precision"]), 2),
            fmt_int(float(timer_m["hits"])),
            fmt_pct(float(timer_m["onset_recall"]), 2),
            fmt_dec(float(timer_m["rmse"]), 4),
        ],
    ]
    macros.append(make_macro("BenchRows", bench_rows, space_before=(3, 9, 17)))

    # 3. Feature ablation (65k LightGBM) - adding Gated Onset Hits!
    tv = read_csv(OUT / "tab_validation.csv")
    tl = {r["model"]: r for r in read_csv(OUT / "tab_locked.csv")}
    fe_rows = []
    for i, name in enumerate(("历史 H", "H + 日历", "+ 区域属性", "+ 全市历史"), 1):
        key = f"gb{i}"
        locked = tl[key]
        fixed15 = [r for r in tv if r["model"] == key and int(float(r["param"])) == 15][0]
        trow = tm[key]
        nrow = norm[key]
        fe_rows.append([
            name,
            int(float(locked["features"])),
            fmt_dec(fnum(fixed15["onset_ap"]), 3),
            int(float(locked["param"])),
            fmt_dec(fnum(trow["ap"]), 3),
            fmt_dec(fnum(trow["onset_ap"]), 3),
            fmt_int(float(trow["hits"])),
            fmt_int(float(nrow["hits"])),
        ])
    macros.append(make_macro("FeatureRows", fe_rows))

    # 4. Transition decomposition (Diagnosis)
    trans = {(r["model"], r["state"]): r for r in read_csv(OUT / "test_transitions.csv")}
    trans_rows = []
    for state, label in (("stay_normal", "持续正常 ($0\\to0$)"),
                         ("persistent", "持续高位 ($1\\to1$)"),
                         ("onset", "新发 ($0\\to1$)"),
                         ("recovery", "恢复 ($1\\to0$)")):
        a = trans[("A_17", state)]
        c = trans[("C_17", state)]
        d = trans[("D_17", state)]
        trans_rows.append([
            label,
            fmt_int(float(a["n"])),
            fmt_dec(fnum(a["mean_current"]), 3),
            fmt_dec(fnum(a["mean_actual"]), 3),
            fmt_dec(fnum(a["mean_prediction"]), 3),
            fmt_int(float(a["alerted"])),
            fmt_int(float(c["alerted"])),
            fmt_int(float(d["alerted"])),
        ])
    macros.append(make_macro("TransitionRows", trans_rows))

    # 5. Controlled 65k Objective Ablation (3-seed mean + range, WITH gated onset hits!)
    abl_rows = []
    for code, label in (("A", "Patch-Reg（纯回归）"),
                        ("B", "Patch-Cls（纯分类）"),
                        ("C", "Patch-Dual（回归+分类双头）"),
                        ("D", r"Patch-DualW（双头+加权 $\beta=8$）")):
        s_rows = [tm[f"{code}_{s}"] for s in (17, 29, 43)]
        g_rows = [norm[f"{code}_{s}"] for s in (17, 29, 43)]
        ap = statistics.mean(fnum(r["ap"]) for r in s_rows)
        oap = statistics.mean(fnum(r["onset_ap"]) for r in s_rows)
        hits_l = [int(float(r["hits"])) for r in s_rows]
        ghits_l = [int(float(r["hits"])) for r in g_rows]
        prec = statistics.mean(fnum(r["precision"]) for r in s_rows)
        fp = statistics.mean(float(r["fp"]) for r in s_rows)
        rmse_vals = [fnum(r["rmse"]) for r in s_rows if fnum(r["rmse"]) is not None]
        rmse = statistics.mean(rmse_vals) if rmse_vals else None
        abl_rows.append([
            label,
            fmt_dec(ap, 3),
            fmt_dec(oap, 3),
            f"{statistics.mean(hits_l):.1f} ({min(hits_l)}--{max(hits_l)})",
            fmt_pct(prec, 2),
            fmt_int(fp),
            f"{statistics.mean(ghits_l):.1f} ({min(ghits_l)}--{max(ghits_l)})",
            fmt_dec(rmse, 4),
        ])
    macros.append(make_macro("AblationRows", abl_rows))

    # 6. Full-data 554,400-row Systematic Comparison Table (STRICTLY aligned 554k, 3-seed ensemble)
    imp_rows_raw = read_csv(OUT / "improve20" / "metrics.csv")
    imp = {(r["split"], r["model"], r["seed"]): r for r in imp_rows_raw}

    def imp_row(key, label, gated_str, bold_hits=False):
        vr = imp[("val", key, "ensemble")]
        tr = imp[("test", key, "ensemble")]
        vhits = fmt_int(float(vr["hits"]))
        thits = fmt_int(float(tr["hits"]))
        orec = fmt_pct(fnum(tr["onset_recall"]), 2)
        oap = fmt_dec(fnum(tr["onset_ap"]), 3)
        prec = fmt_pct(fnum(tr["precision"]), 2)
        fp = fmt_int(float(tr["fp"]))
        if bold_hits:
            thits = f"\\textbf{{{thits}}}"
            orec = f"\\textbf{{{orec}}}"
            oap = f"\\textbf{{{oap}}}"
        return [label, gated_str, vhits, thits, orec, oap, prec, fp]

    full_spec = [
        # Group 1: Full-data baselines
        ("D00", "高位分类神经基线（Base-High）", "否", False),
        ("D00-gate", "高位分类神经基线 + 前态门控", "是", False),
        ("D01", "直接新发神经基线（Base-Onset）", "否", False),
        ("D01-gate", "直接新发神经基线 + 前态门控", "是", False),
        ("GB-H", "原特征高位 LightGBM（30 维）", "否", False),
        ("GB-H-gate", "原特征高位 LightGBM + 前态门控", "是", False),
        # Group 2: Loss & transition modeling
        ("D04", "状态转移双头模型（TransDualHead）", "是", False),
        ("D05", "有序阈值辅助学习", "否", False),
        ("D02", "Focal 损失（负例对照）", "否", False),
        ("D03", "难负例成对排序（负例对照）", "否", False),
        # Group 3: Multiscale temporal & spatio-temporal architectures
        ("D07", "因果空洞卷积分支（CausalTCN）", "否", False),
        ("D09", "同刻相似日检索", "否", False),
        ("D13", "分层历史新发率（HierRisk-NN）", "否", False),
        ("D10", "谐波季节残差", "否", False),
        # Group 4: Auto-selected regression recipes (TimeRecipe)
        ("D18", "TimeRecipe 归一化分块 GRU（RMSE 0.0435）", "否", False),
        ("D17", "TimeRecipe 分块双向 GRU（RMSE 0.0460）", "否", False),
        # Group 5: Onset-targeted GBDT & Heterogeneous Fusion
        ("D16", "时间前推树教师蒸馏", "否", False),
        ("GB-E", "同特征新发 LightGBM（30 维）", "否", False),
        ("GB-Eplus", "增强特征新发 LightGBM（50 维）", "否", False),
        ("D15", "门控神经 + 增强树等权秩融合（Fusion）", "是", True),
    ]
    full_rows = [imp_row(*item) for item in full_spec]
    macros.append(make_macro("FullDataRows", full_rows, space_before=(6, 10, 14, 16)))

    # 7. Online hourly vs Offline daily comparison on Full-data 554k models
    amh = read_csv(OUT / "improve20" / "audit_month_hourly.csv")
    amh_hourly = {r["model"]: r for r in amh if r["policy"] == "hourly"}
    online_rows = []
    for key, label in (("D00-gate", "高位分类神经 + 门控"),
                       ("GB-H-gate", "原特征高位 LightGBM + 门控"),
                       ("GB-Eplus", "增强特征新发 LightGBM"),
                       ("D15", "门控神经 + 增强树融合（Fusion）")):
        td = imp[("test", key, "ensemble")]
        th = amh_hourly[key]
        bold = (key == "D15")
        dhits = fmt_int(float(td["hits"]))
        hhits = fmt_int(float(th["hits"]))
        hrec = fmt_pct(fnum(th["onset_recall"]), 2)
        hprec = fmt_pct(fnum(th["precision"]), 2)
        hfp = fmt_int(float(th["fp"]))
        if bold:
            dhits = f"\\textbf{{{dhits}}}"
            hhits = f"\\textbf{{{hhits}}}"
            hrec = f"\\textbf{{{hrec}}}"
        online_rows.append([
            label,
            dhits,
            fmt_pct(fnum(td["onset_recall"]), 2),
            hhits,
            hrec,
            hprec,
            hfp,
        ])
    macros.append(make_macro("OnlineHourlyRows", online_rows))

    # 8. Budget & threshold sensitivity (from budget.csv, threshold_transfer.csv, normal_only_policy.csv)
    budget = read_csv(OUT / "budget.csv")
    transfer = read_csv(OUT / "threshold_transfer.csv")

    def pick_sens(label, subset):
        by_m = {r["model"]: r for r in subset}
        return [
            label,
            fmt_int(float(by_m["A_17"]["onsets"])),
            fmt_int(float(by_m["A_17"]["hits"])),
            fmt_int(float(by_m["C_17"]["hits"])),
            fmt_int(float(by_m["D_17"]["hits"])),
            fmt_int(float(by_m["gb4"]["hits"])),
        ]

    sens_rows = []
    for frac in (0.01, 0.02, 0.05):
        sub = [r for r in budget if abs(float(r["budget"]) - frac) < 1e-6 and r["hourly"] == "False"]
        sens_rows.append(pick_sens(f"全域日选 {int(frac * 100)}\\%", sub))
    sens_rows.append(pick_sens("逐小时分配（每日 66 条）", [r for r in budget if r["hourly"] == "True"]))
    sens_rows.append(pick_sens("前态门控（每日 66 条）", list(norm.values())))
    for tau in (0.7, 0.9):
        sub = [r for r in transfer if abs(float(r["tau"]) - tau) < 1e-6]
        sens_rows.append(pick_sens(f"阈值 $\\tau={tau}$（日选 1\\%）", sub))
    macros.append(make_macro("SensRows", sens_rows, space_before=(3, 5)))

    # 9. Causal 5-min reconstruction audit
    raw_c = {(r["source"], r["model"]): r for r in read_csv(OUT / "causal_comparison.csv")}
    cov = {r["split"]: r for r in read_csv(OUT / "causal_coverage.csv")}["test"]
    causal_rows = []
    for src, label in (("published", "公开小时面板 / 原权重"),
                       ("frozen_on_past", "纯因果重建 / 原权重迁移"),
                       ("past_only", "纯因果重建 / 重新拟合")):
        causal_rows.append([
            label,
            fmt_int(float(raw_c[(src, "A")]["onsets"])),
            fmt_int(float(raw_c[(src, "A")]["hits"])),
            fmt_int(float(raw_c[(src, "C")]["hits"])),
            fmt_int(float(raw_c[(src, "D")]["hits"])),
        ])
    macros.append(make_macro("CausalAuditRows", causal_rows))
    macros.append(f"\\newcommand{{\\CausalSample}}{{{fmt_int(float(cov['eligible']))}}}")
    macros.append(f"\\newcommand{{\\CausalShare}}{{{100 * float(cov['eligible']) / float(cov['all_n']):.1f}}}")
    macros.append(f"\\newcommand{{\\CausalMatch}}{{{100 * float(cov['state_agreement']):.2f}}}")
    macros.append(f"\\newcommand{{\\CausalAlerts}}{{{fmt_int(float(raw_c[('past_only', 'A')]['alerts']))}}}")

    out_path = FIG / "paper_tables.tex"
    out_path.write_text(
        "% Auto-generated from 结果/*.csv by 实验/build_paper_tables.py\n"
        + "\n\n".join(macros)
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path} ({len(macros)} macros)")


if __name__ == "__main__":
    main()

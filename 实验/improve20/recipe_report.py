"""Render the TimeRecipe part of the project-root report from measured results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


NAMES = {
    "D17": "分块＋双向 GRU",
    "D18": "分块＋双向 GRU＋窗口归一化",
    "D19": "分块＋双向 GRU＋双路分解",
    "D20": "分块＋Transformer",
    "R17-top1": "频域＋复数双向 GRU",
}
SPEC_IDS = dict(zip(NAMES, ("17", "18", "19", "20", "22")))
SOURCE = "https://github.com/AdityaLab/TimeRecipe/blob/0c8a8db9e2d38b5f68e3a78f199b65f5cdfffeb5"
RANKS = "https://github.com/AdityaLab/TimeRecipeResults/tree/d2dc31ecf08afc064c00e06ada76489b8cdc74db/notebooks/rank_book"
TFB = "https://github.com/decisionintelligence/TFB/blob/889459188ec89c9cb3c7e5ec40f30b8c0c5c2529/characteristics_extractor/Characteristics_Extractor.py"


def _ensemble_rows(metrics):
    selected = metrics.loc[
        metrics["seed"].astype(str).eq("ensemble")
        & metrics["model"].isin(NAMES)
        & metrics["split"].isin(("val", "test"))
    ].set_index(["split", "model"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([("val", "test"), NAMES], names=["split", "model"])
    missing = expected.difference(selected.index)
    if len(missing):
        raise ValueError(f"Missing measured TimeRecipe ensembles: {missing.tolist()}")
    fields = ["hits", "rmse", "mae", "onset_ap", "precision"]
    numeric = selected.loc[expected, fields].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Incomplete metrics in TimeRecipe ensemble results")
    return numeric.loc["val"], numeric.loc["test"]


def _best(frame, fields, ascending):
    ranked = frame.sort_values(fields, ascending=ascending, kind="stable")
    return ranked.index[ranked[fields].eq(ranked.iloc[0][fields]).all(axis=1)].tolist()


def _describe(frame, ids, metric):
    if metric == "hits":
        value = f"{int(frame.at[ids[0], metric])} 次新发命中"
    else:
        value = f"RMSE {frame.at[ids[0], metric]:.5f}"
    return f"{'、'.join(ids)}（{value}）"


def _effect(frame, model):
    hits = int(frame.at[model, "hits"] - frame.at["D17", "hits"])
    change = (f"多命中 {hits} 次" if hits > 0 else
              f"少命中 {-hits} 次" if hits < 0 else "新发命中数持平")
    delta = frame.at[model, "rmse"] - frame.at["D17", "rmse"]
    error = (f"RMSE {'增加' if delta > 0 else '降低'} {abs(delta):.5f}"
             if abs(delta) >= 0.000005 else "RMSE 按五位小数计变化小于 0.00001")
    return f"{change}，{error}"


def sections(metrics_df) -> str:
    """Create Markdown for the four TimeRecipe directions and their extra candidate."""
    val, test = _ensemble_rows(metrics_df)
    spec = json.loads(Path(__file__).with_name("recipe_spec.json").read_text())
    lines = [
        "## TimeRecipe 如何推荐配方，推荐在 UrbanEV 上是否成立",
        "",
        "TimeRecipe（ICLR 2026）用既有预测任务的经验估计新任务上各架构的相对名次。"
        "这里采用作者的单变量版本。每个样本只输入一个区域过去 168 小时的不可用率，预测下一小时的连续不可用率。"
        "源码中的 `feature` 表示网络内部处理表示的轴，每次预测仍只读取一个区域。"
        "五个实测配方均沿用均方误差训练，每个种子按验证 RMSE 选轮，再平均三个种子的逐点预测。"
        "同一预测既用于计算误差，也用作每日固定预算预警的排序分数。"
        f"[会议论文](https://openreview.net/forum?id=CsoR8ztROC)｜[作者单变量推荐笔记本]({SOURCE}/notebook/lightgbm_s.ipynb)",
        "",
        "### 推荐器的训练与候选来源",
        "",
        "作者公开了各外部任务按 MSE 和 MAE 平均名次得到的排行榜。我们从 18 个数据集或频率组、54 种任务中读取 5,176 条排行记录，"
        "覆盖 120 种可枚举架构中的 104 种。依照作者的数据处理，每种任务只取前 30 条，得到 1,620 条元训练样本。"
        "LightGBM 以排行榜中的平均名次为回归目标，使用 100 棵提升树，学习率 0.05。"
        "输入包括五个架构开关或选项、预测步长与回看长度之比，以及五项序列描述量。"
        "作者仓库未提供笔记本读取的完整加工表和现成的选择器权重，本实验据公开榜单和原始序列重新拟合。"
        f"[外部排行榜]({RANKS})｜[推荐器重建程序](实验/improve20/recipe_selector.py)",
        "",
        "UrbanEV 描述量仅使用训练期 2,184 个小时，先逐区提取，再对 275 区取均值。"
        "转移矩阵特征为 0.00985，水平偏移为 0.22311，季节强度为 0.77958，趋势强度为 0.33307，ADF 检验的平均 p 值为 0.00410。"
        "将这组任务特征与所有架构组合输入 LightGBM，预测名次越小，外部经验给出的优先级越高。"
        "下表依外部推荐从高到低排列。“外部顺位”是 120 种组合的排序位置，“预测名次”是树模型输出的连续值。"
        "验证列括号内为五个实测组合在该指标上的名次，同值并列。"
        f"[特征提取定义]({TFB})｜[原始输入来源与校验值](实验/improve20/recipe_inputs.json)｜[完整推荐表](结果/improve20/recipe/recommendations.csv)",
        "",
        "| 编号及配方 | 外部顺位 | 预测名次 | 验证 RMSE（名次）↓ | 验证新发命中（名次）↑ | 测试 RMSE ↓ | 测试 MAE ↓ | 测试新发命中 ↑ | 测试新发 AP ↑ | 测试高不可用精确率 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rmse_rank = val.rmse.rank(method="min", ascending=True)
    hit_rank = val.hits.rank(method="min", ascending=False)
    for model in sorted(NAMES, key=lambda key: spec[SPEC_IDS[key]]["position"]):
        caption = NAMES[model]
        v, t = val.loc[model], test.loc[model]
        config = spec[SPEC_IDS[model]]
        lines.append(
            f"| {model} {caption} | {config['position']} | {config['predicted_rank']:.3f} | "
            f"{v.rmse:.5f}（{int(rmse_rank[model])}） | {int(v.hits)}（{int(hit_rank[model])}） | {t.rmse:.5f} | {t.mae:.5f} | {int(t.hits)} | "
            f"{t.onset_ap:.4f} | {t.precision:.1%} |"
        )
    lines.extend([
        "",
        "### 方向 17–20 的单模块对照",
        "",
        "**方向 17 · 分块双向 GRU（D17）。** 将历史窗口切为长 16 小时、步长 8 小时的重叠片段，"
        "再让双向 GRU 编码可观测历史。这个配方在有外部实测记录的组合中获得最高推荐。"
        "采用原始不可用率作输入，以保留区域所处的绝对水平。后三个方向各只调整 D17 的一个架构选项。"
        "[PatchTST 的分块方法](https://openreview.net/forum?id=Jbdc0vTOcol)｜[GRU](https://aclanthology.org/D14-1179/)",
        "",
        "**方向 18 · 历史窗口归一化（D18）。** 每个样本按自身历史窗口的均值和标准差对输入变换，输出时还原到原始量纲。"
        "该对照检验削弱区域间水平和波动尺度差异后，编码器能否更好地预测变化。"
        f"相对 D17，验证期{_effect(val, 'D18')}，测试期{_effect(test, 'D18')}。"
        "[可逆实例归一化的思想来源](https://openreview.net/forum?id=cGDAkQo1C0p)",
        "",
        "**方向 19 · 双路趋势与残差预测（D19）。** 用 25 小时移动平均提取平滑分量，另一支处理原序列减去平滑分量的残差，两支输出相加。"
        "两支分别学习权重，参数数目由 9,267 增至 18,534，性能差也可能来自容量增加。"
        f"相对 D17，验证期{_effect(val, 'D19')}，测试期{_effect(test, 'D19')}。"
        "[DLinear 的分解预测](https://arxiv.org/abs/2205.13504)",
        "",
        "**方向 20 · 分块自注意力（D20）。** 沿用 D17 的重叠窗口和输出方式，改以单层单头 Transformer 编码片段。"
        "这个对照检验片段间直接注意力能否改善下一小时预测。"
        f"相对 D17，验证期{_effect(val, 'D20')}，测试期{_effect(test, 'D20')}。"
        "[Transformer](https://arxiv.org/abs/1706.03762)",
        "",
        "**方向 17 的补充配方 · 频域复数 GRU（R17-top1）。** 放开“外部榜单曾实际跑过该组合”的限制后，LightGBM 将此组合排在第一。"
        "它把 168 小时历史变换为 85 个复数频率系数，用双向复数 GRU 和投影处理后再逆变换。"
        "在作者的特征轴配置下，这 85 个系数作为一次输入共同进入 GRU。单区域只有一个通道，因此这里的循环轴长为 1，"
        "双向模块各执行一步门控。逆变换显式使用 169 点以保留下一小时的预测位置。"
        "GPU 版本以逐门复数运算实现原 GRU，权重名称、双向输出和梯度均与原生 CPU 实现核对。"
        f"相对 D17，验证期{_effect(val, 'R17-top1')}，测试期{_effect(test, 'R17-top1')}。"
        "原学习率 0.002 下种子 29 在第三轮出现非有限预测。为统一比较这三个种子，外部总榜首推配方全部用学习率 0.0003、梯度范数上限 0.5 从头重跑。其表现同时受结构和稳定训练设置影响。本配方与 D17 同属方向 17。"
        "[适配代码](实验/improve20/recipe.py)｜[源码输出一致性核验](结果/improve20/recipe/source_audit.json)｜"
        "[复数门控输出和梯度核验](结果/improve20/recipe/complex_gru_equivalence.json)",
        "",
        "### UrbanEV 上的配方选择",
        "",
    ])
    rank_fields = ["hits", "onset_ap", "precision"]
    v_alert = _best(val, rank_fields, False)
    t_alert = _best(test, rank_fields, False)
    v_rmse = _best(val, ["rmse"], True)
    t_rmse = _best(test, ["rmse"], True)
    locked_alert_test = "、".join(_describe(test, [m], "hits") for m in v_alert)
    locked_rmse_test = "、".join(_describe(test, [m], "rmse") for m in v_rmse)
    val_agree = ("进入验证优胜组" if "R17-top1" in v_alert else "未取得验证预警首位")
    lines.extend([
        f"**按预警目标仅用验证期选择。** 五个配方中，按新发命中数、新发 AP、高不可用精确率依次比较，验证期首位为{_describe(val, v_alert, 'hits')}。"
        f"固定该选择后，测试期得到{locked_alert_test}。LightGBM 的全空间第一推荐{val_agree}。",
        "",
        f"**按连续预测误差仅用验证期选择。** 最低验证误差由{_describe(val, v_rmse, 'rmse')}取得，对应的测试结果为{locked_rmse_test}。"
        "该选择直接考察不可用率的预测精度，预警指标还取决于最高分样本中包含多少刚进入高位的区域。",
        "",
        f"**测试期事后比较。** 按同一预警规则回顾，测试期排在首位的是{_describe(test, t_alert, 'hits')}。"
        f"测试 RMSE 最低的是{_describe(test, t_rmse, 'rmse')}。这两项排序仅描述该测试期，不参与选型。",
        "",
        "### 推荐结果的适用范围",
        "",
        "UrbanEV 的预测长度与回看长度之比为 1/168 ≈ 0.00595，外部元训练样本的范围为 0.1–7.5。"
        "外部榜单按连续误差构造且只用前 30 条训练，分数难以刻画尾部配方，也未直接学习预算内新发命中。"
        "全空间首推的频域复数 GRU 在所读取的 5,176 条外部记录中没有同配置成绩，因此特别依赖跨组合推断。",
        "",
        "参考数据描述量使用各序列末端至多 2,184 个观测，M4 每个频率固定抽取 64 条序列，PEMS 取末个传感器。"
        "四份 PEMS 单变量档案中的配置字符串标记为 `ftM`，按公开档案归组无法确认其原实验是否严格单变量。"
        "若改为每个 UrbanEV 区分别推荐，频域复数 GRU 在 83/275 区排第一，D17 在 66/275 区排第一。"
        "只考虑有外部成绩的组合时，D17 在 146/275 区排第一。去掉 M4 重拟合，全空间首位变为 D17。"
        "去掉 PEMS，首位变为反转嵌入加 MLP。这些变化限定了全市平均特征下推荐的解释范围。"
        "[逐区描述量](结果/improve20/recipe/profile_series.csv)｜[分组与去数据集敏感性](结果/improve20/recipe/ranking_sensitivity.json)",
    ])
    return "\n".join(lines)

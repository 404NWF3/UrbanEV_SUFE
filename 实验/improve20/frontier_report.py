"""Render the earlier author-implementation benchmarks for the combined study report."""
import csv
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[2] / "结果"
SUPERVISED = [
    ("PatchTST", "PatchTST", "yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9"),
    ("TimeMixer", "TimeMixer", "kwuking/TimeMixer/tree/e24610583b36fdd8c76cc17a8df4e65759a5f460"),
    ("DLinear", "DLinear", "cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6"),
    ("Informer", "Informer", "zhouhaoyi/Informer2020/tree/29f2a739226a509202a092b464163da81fa74960"),
    ("iTransformer-1", "iTransformer，单区", "thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124"),
    ("iTransformer-275", "iTransformer，275 区", "thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124"),
]


def sections() -> str:
    with (RESULTS / "frontier_test_metrics.csv").open(encoding="utf-8", newline="") as src:
        models = {(r["model"], int(r["seed"])): r for r in csv.DictReader(src)}
    timer = json.loads((RESULTS / "timer_zeroshot" / "run.json").read_text(encoding="utf-8"))
    lines = [
        "## 前沿时序模型能否预警首次越线？",
        "",
        "原论文另有 19 次归档实验，其中 18 次为作者源码监督训练，1 次为 Timer 冻结权重推理。"
        "它们在同一测试期的 389,400 个区域小时中，按预测不可用率每天取前 66 名，共分配 3,894 个名额，观察到 993 次新发。"
        "五种监督架构均以 168 小时历史预测下一小时，使用相同的 65,536 个训练目标、五轮训练及每轮 128 次 AdamW 更新，"
        "按同一份 12 月验证子样本的 MSE 选轮。下表列出各单模型成绩。本轮 20 个改进方向使用全量训练行，主表还合并了三个种子的分数，解读跨表差距时需考虑这两项差异。"
        " [逐种子测试指标](结果/frontier_test_metrics.csv) · [验证指标](结果/frontier_validation.csv)",
        "",
        "| 监督模型（作者源码） | 新发命中（17 / 29 / 43） | RMSE（17） | 新发 AP（17） | 误报（17） |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, title, repo in SUPERVISED:
        primary = models[key, 17]
        hits = " / ".join(models[key, seed]["hits"] for seed in (17, 29, 43))
        lines.append(
            f"| [{title}](https://github.com/{repo}) | {hits} | {float(primary['rmse']):.4f} "
            f"| {float(primary['onset_ap']):.3f} | {primary['fp']} |"
        )
    patch, mixer = models["PatchTST", 17], models["TimeMixer", 17]
    zero = timer["test"]
    lines.extend([
        "",
        f"主种子下，作者版 PatchTST 的 RMSE 最低。TimeMixer 多命中 "
        f"{int(mixer['hits']) - int(patch['hits'])} 次新发，误报从 {patch['fp']} 条变为 {mixer['fp']} 条。"
        "另两个种子也呈现相同的命中排序。iTransformer 的 275 区配置可读取同期其他区域的历史，损失只取共同训练清单内的目标。"
        "跨区输入在种子 17 上多命中 6 次，在 29 和 43 上分别少命中 2、8 次。",
        "",
        f"**Timer 零样本。** ICML 2024 作者版冻结全部 {timer['parameters']:,} 个参数，每区读取此前 "
        f"{timer['history_hours']} 小时，取下一个 96 小时预测块的第一小时。一次推理命中 {zero['hits']}/993 次新发，"
        f"误报 {zero['fp']} 条，RMSE 为 {zero['rmse']:.4f}，新发 AP 为 {zero['onset_ap']:.3f}。"
        "它使用外部预训练权重及四倍长的历史，在 UrbanEV 上没有更新或筛选权重。预训练语料与测试序列的逐条重合情况未经核验。"
        f" [作者代码与权重入口](https://github.com/thuml/Large-Time-Series-Model/tree/{timer['source_revision']}/scripts) · "
        "[Timer 运行与测试指标](结果/timer_zeroshot/run.json)",
        "",
        "GPT4TS 采用预训练语言模型并在下游时序任务上微调部分参数。按本项目暂缓语言大模型微调的范围，GPT4TS 未列入实测。"
        " [GPT4TS 作者源码](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All)",
    ])
    return "\n".join(lines)

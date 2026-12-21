# UrbanEV · 从高位状态预测到首次越线预警

[论文 PDF](output/pdf/首次越线预警.pdf) · [LaTeX 源稿](output/pdf/首次越线预警.tex) · [源稿与图表](output/首次越线预警_源稿与图表.zip) · [核验说明](output/pdf/核验说明.md) · [实验决策](ADR.md)

深圳 275 个区域，每小时提前一步预测不可用率由低于 80% 转为不低于 80% 的事件。测试期为 2023 年 1 至 2 月，每天 66 条预警，共 993 次新发。全域名单容易反复选中已经高位的区域。固定抽样 LightGBM 的分数，仅排除前态高位区域，就能从 22 次命中提高到 552 次。[问题诊断](S与E预测差异分析.md)

## 主模型与对照

保留 ADR-024 的树与序列架构。两端各自对种子 17、29、43 求均值，再按 12 月参考分布转换为分位。对当前正常的候选，以 70% 高位 LightGBM 和 30% 多视图序列网络排序。

| 方法 | 12 月校准期日榜 | 测试日榜 | 召回率 | 新发 AP | 测试逐小时 |
|---|---:|---:|---:|---:|---:|
| 六路神经集成 | 489 | 629 | 63.34% | 0.3596 | 598 |
| 高位树，50 项基础统计 | 450 | 616 | 62.03% | 0.3564 | 578 |
| 高位树，加入充电量与时长 | 536 | 684 | 68.88% | 0.4821 | 648 |
| 高位树，再加滞后价格 | 539 | 693 | 69.79% | 0.4824 | 649 |
| 序列网络 | 511 | 667 | 67.17% | 0.4164 | 624 |
| **树与序列融合** | **537** | **696** | **70.09%** | **0.4803** | **645** |

[完整指标](output/pdf/evidence/fusion/metrics.csv) · [配对比较](output/pdf/evidence/fusion/pairs.csv) · [逐事件结果](output/pdf/evidence/fusion/events.csv) · [候选分解](output/pdf/evidence/fusion/test_top67.csv)

日榜在全天 6,600 个候选中取前 66，仅供离线分析。逐小时回放按 2、3、3、3 循环分配名额，只读取当刻和历史分数。融合相对同口径六路神经集成多命中 67 和 47 次，相对 81 项高位树分别为 +3 和 −4 次。两种派单规则下相对高位树的召回差区间均覆盖零。

## 从权重复现论文

在项目根目录使用 Python 3.12。主入口会载入本地权重，重新生成两端的预测，复算六路神经对照、四组树实验、逐日与逐小时名单、七日循环块配对区间和阈值敏感性。默认结果写到临时目录，以下示例指定一个新目录。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r 实验/requirements.txt
python 实验/test_time_boundary.py -v
python 实验/run.py --out .venv/replay
python output/pdf/code/tables.py
```

[主模型权重](结果/ADR024/lag/)含 12 份 LightGBM 原生模型和三份序列网络权重。复现主表无需训练缓存。macOS 下将树端推理放在单线程子进程内，避免多套 OpenMP 运行时冲突。跨平台浮点误差可能影响并列或接近截断线的排序。

从头训练时，使用空目录保留新结果。以下两步采用相同的训练时点和架构。

```bash
python 实验/refit.py --out .venv/refit
python 实验/run.py --weights .venv/refit --out .venv/retrained
```

## 时间边界与历史实验

- 网络的 21 项外部特征按相应训练段拟合标准化参数，正式训练至 11 月末，滚动训练至 10 月末。忽略旧版全期缓存。充电量、时长、电价、服务费均相对目标小时至少滞后一期。
- 12 月用于选轮和分位校准。测试期没有参与标准化、分位拟合或本轮调权。前期实验已多次查看测试结果，需要新时段验证。五分钟占用记录的共同样本覆盖测试行的 47.82%，公开表没有给出实时上传延迟。
- 提交 `c7ce45d` 保留队友 `ee21ec8` 的原始实验快照，含 [外部数据](数据/extra/)、[树实验及权重](结果/tree_exp/)、[神经实验](结果/neural_head/)和 ADR-021 至 ADR-029。90% 整体精确率约束属于独立实验。旧训练和评分脚本可能改写旧汇总，部分依赖原提交未提供的运行缓存。
- 旧神经主模型由 `python 实验/run_adr019.py` 复现。其历史日榜命中 632 次。新旧两种原始融合都使用评估期的分数分布。旧版 698 次还使用了全期外部标准化和目标小时价格。历史实验只作诊断，见 [敏感性对照](结果/ADR024/sensitivity.csv)。`python 实验/tree_exp/audit_archive.py` 用单独补训的诊断权重复算该文件。
- [基准复核](结果/基准/replay_comparison.csv)保留 26 组原始与复跑差异。论文沿用基准归档值，未将其当作新模型的重训结果。数据来自 [UrbanEV 固定版本](https://github.com/IntelligentSystemsLab/UrbanEV/tree/44f2aa0c8d89f192bce00bafb0def74a21b39c68/data)。

## 论文与图表

运行 `python output/pdf/code/tables.py` 核对四张表。重新出图需安装 PyMuPDF、可用中文字体和仓库中的图表检查脚本。在 `output/pdf` 下执行 `latexmk -xelatex -interaction=nonstopmode -halt-on-error 首次越线预警.tex` 即可编译。修改后的图表使用 `output/pdf/figures`，根目录的图表为前期研究留档。

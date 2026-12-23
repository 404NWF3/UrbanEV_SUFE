# 附录 A 复现实验

使用项目根目录下的原始面板、实验代码和 80% 主模型权重。70% 和 90% 的模型在独立目录中训练，未改写主实验。复现时使用 Python 3.12 与 实验/requirements.txt。以下命令从项目根目录运行。

```bash
work=$(mktemp -d)
python output/pdf/code/sensitivity_fit.py "$work"
python output/pdf/code/sensitivity_score.py "$work"
python output/pdf/code/sensitivity.py "$work"
python output/pdf/code/sensitivity_checks.py "$work"
python output/pdf/code/hourly_comparison.py
/usr/bin/python3 output/pdf/code/figures.py budget threshold
```

如使用随附的 weights.zip，将其中的 70、90 两个目录解压到 $work 后跳过训练。图形导出沿用本机 Matplotlib、PyMuPDF 和项目中的 nature-figure 检查脚本。重新训练时浮点差异可能影响得分接近的样本排序。模型训练使用 2 个 CPU 线程。LightGBM 的早期特征和网络中的越线先验均从该阈值下的 Panel.state 生成。没有重新选择融合权重。

- grid.csv 记录每个阈值、每日名额、模型和排序方式的结果。tau 为百分数，day 为全天统一排序，hour 为逐小时排序。direct 沿用 80% 模型给出的融合得分，仅更新候选资格与真实标签。matched 按评估阈值训练。80% 时这两行相同。tree 和 net 是相同阈值下两个单模型的原始得分。ceiling 为已知实际事件时按各时段配额能命中的理论上限。precision、recall、lo、hi 为百分数，ap 取值为 0 至 1。
- daily.csv 为相同设置的逐日事件与命中数。测试期为 2023 年 1 月 1 日至 2 月 28 日。
- paired.csv 中每行以 matched 减去 ref，pp、lo、hi 均以百分点为单位。jan 和 feb 为两个月各自的净命中数。按同一组日期配对，使用长度 7 天的循环块抽样 5000 次，随机种子为 2408，区间不作多重比较校正。
- transitions.csv 记录每日名额为 66 时，81 项特征高占用树排除当前高占用区域前后的四种状态转移。
- selection.csv 记录不同阈值及随机种子下神经网络在 12 月验证集上选中的轮次。

- hourly.csv 和 overlap.csv 为附录 A.1 的逐小时越线、名额与各模型命中重合情况，由 evidence/fusion/events.csv 计算。召回率差按逐小时减全天计算。

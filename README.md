# UrbanEV · 从高位状态预测到首次越线预警

[论文 PDF](UrbanEV_论文草稿.pdf) · [LaTeX 源码](UrbanEV_论文草稿.tex) · [为什么 S 准而 E 难](S与E预测差异分析.md) · [队友的实验决策记录](ADR.md)

一个区域已经高位，下一小时仍高位，计作一次正确的状态预测 **S**。只有从正常转为高位，才计作需要提前提醒的新发 **E**。测试期的高位样本中有 84.6% 来自延续。固定每日 66 条预警，常规 LightGBM 的高位精确率为 94.89%，却只命中 22 次新发。沿用分数，排除当前已高位的区域，命中数升至 552 次。

**论文只提出 ADR-019 多视图神经排序集成。** 列表排序组占 50%，卷积组占 25%，四路基础预测合计占 25%。各路先平均三个随机种子的分数，再门控、取排名分位，最后加权生成一份每日名单。

| 评估期 | 命中 / 新发总数 | 新发召回率 | 新发精确率 | 新发 AP |
|---|---:|---:|---:|---:|
| 2022 年 12 月验证 | 489 / 1,060 | 46.13% | 23.90% | 0.2921 |
| 2023 年 1—2 月测试 | **632 / 993** | **63.65%** | **16.23%** | **0.3604** |

分位在整个评估期内计算，每日再统一截断。以上是离线回测。测试期在先前研究中已被查看。与全量增强树相比净增 13 次，七日块配对重采样的召回率差 95% 区间为 −2.19 至 +3.85 个百分点，尚不足以认定优势稳定。

## 论文与实验的对应关系

| 研究问题 | 代码 | 可核对的结果 |
|---|---|---|
| 持续高位为什么容易预测 | [数据与时间切分](实验/data.py) · [自相关与转移](实验/explore.py) | [样本构成](结果/分析/split_eda.csv) · [分箱风险](结果/分析/transition_by_level.csv) |
| 同一组分数为何漏掉新发 | [基准入口](实验/基准/run.py) · [评分规则](实验/metrics.py) | [全域名单](结果/基准/test_metrics.csv) · [门控后](结果/基准/normal_only_policy.csv) · [调参](结果/基准/tuning/调参报告.md) |
| 排除已高位的区域后还有哪些漏检 | [错误诊断](实验/neural_head/error_diag.py) · [空间诊断](实验/neural_head/spatial_diag.py) | [12 月漏检](结果/neural_head/diagnostics/val_hit_miss_summary.csv) · [排名分布](结果/neural_head/diagnostics/val_miss_rank_buckets.csv) |
| 如何形成并解释一份名单 | [论文复现入口](实验/run.py) · [网络](实验/neural_head/heads.py) · [训练](实验/neural_head/train_head.py) · [ADR-019 加权](实验/neural_head/final_ensemble_latest.py) | [队友原始结果](结果/neural_head/final_ensemble_latest.json) · [截断案例](结果/ADR019/cutoff_example.csv) · [逐日比较](结果/ADR019/paired_days.csv) |

## 复现

仓库已含数据和权重。以下命令在项目根目录运行，使用 uv、Python 3.12、CPU 与[固定依赖](实验/requirements.txt)。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r 实验/requirements.txt
python 实验/run.py
```

默认入口加载[本次按队友配置重训的六个权重](结果/ADR019/checkpoints.csv)和[旧四路归档分数](结果/improve20/scores/)，调用队友原始加权代码。程序核对每日 66 条、入选资格、各项分数之和及归档命中数，打印临时结果目录。可用 `--out` 指定空目录，查看逐条贡献、逐日配对和漏检统计。原始训练缓存未随 PR 提交，直接运行队友目录下的评分脚本会依赖本地缓存，部分还会改写原始汇总。

```bash
python 实验/基准/run.py
python 实验/explore.py
python 实验/make_paper_figures.py
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=.venv/tex UrbanEV_论文草稿.tex
```

基准入口在独立目录重跑周期、表格、轻量神经网络、全量树基准与整点重建检查。仅复核全量树可加 `--trees-only`。探索与绘图脚本分别刷新 `结果/分析/` 和 `图表/`。绘图需系统有中文字体。编译后的文稿在 `.venv/tex/`，根目录保留已检查的版本。

<details>
<summary>从训练开始复现 ADR-019</summary>

以下训练命令使用队友原始入口，文件写入 Git 忽略的 `结果/neural_head/runs/`。已有同名缓存时会覆盖，请保留所需的本地副本。

```bash
for seed in 17 29 43; do
  python 实验/neural_head/train_head.py --variant custom --time 1 --prior 1 --aux-onset --name lw02_ao --prior-version v1 --listwise-weight 0.2 --seed "$seed"
  python 实验/neural_head/train_head.py --variant custom --time 1 --prior 1 --aux-onset --name conv_ao --prior-version v2 --conv-head --seed "$seed"
done
python 实验/run.py --weights 结果/neural_head/runs
```

旧四路可以从归档权重重新打分。下列命令中的输出路径需尚未创建。为第一条命令增加 `--train` 可重训四路。第二条命令会逐项报告与归档的差异。

```bash
python 实验/improve20/driver.py --out .venv/four
python 实验/run.py --scores .venv/four/scores --compare
```

</details>

## 分支范围与复核记录

- 本分支从 `858075f` 建立。PR #2 的 [ADR](ADR.md)、[15 个脚本](实验/neural_head/)和 [40 个结果文件](结果/neural_head/)按原路径保留。早期滚动结果中 2,257 次为 11—12 月合计，修正见 ADR-015，11 月单月为 1,197 次。不要把旧版 rolling 诊断当作独立的 11 月证据。
- `improve20` 沿用原路径以兼容队友的导入与文件读取，仅保留共享编码器、先验和 ADR-019 所需的 D00-gate、D04、D07、D13。原搜索、集群脚本和其他模型的权重仍在上述历史提交中。六种常规时序回归仅保留[18 次历史训练汇总](结果/基准/frontier_test_metrics.csv)。
- 按默认入口复算，三组组件和最终集成的命中数均与归档相同，AP 的微小浮点差异不影响论文精度。改用 CPU 从旧权重重算四路时，四路均值单独排验证榜为 457 次，归档为 458 次，最终集成仍为 489 和 632 次。
- [基准复跑对照](结果/基准/replay_comparison.csv)列出原表与本机的 26 组结果。xPatch 的全域命中由 40 变为 52、门控后由 403 变为 410。随机森林的门控命中由 529 变为 528，部分 AP 和精确率也有差异。论文表格保留原始基准口径，xPatch 不用于主结论。
- 小时计数与站点容量来自 [UrbanEV 固定版本](https://github.com/IntelligentSystemsLab/UrbanEV/tree/44f2aa0c8d89f192bce00bafb0def74a21b39c68/data)。[五分钟重建来源](结果/基准/causal_source.json)仅用于数据口径检查。

# DLinear、Informer 与 TimeMixer 的 UrbanEV 实现

三个模型每次接收同一交通区前 168 小时的充电桩不可用率，输出下一小时不可用率的一个实数。各区共用模型参数，小时序列按时间先后输入。训练目标为一步预测的均方误差，预警时按连续预测值排序。此设定沿用论文中紧凑 PatchTST 的回归任务。复现训练时，`实验/frontier.py` 通过 `frontier_models/other_models.py` 调用模型。

| 模型和论文 | 作者仓库与固定版本 | 此处使用的预测结构 | 可训练参数 |
| --- | --- | --- | ---: |
| [DLinear，AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/26317) | [cure-lab/LTSF-Linear，0c113668](https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6) | 原版 25 点滑动平均分解趋势与余项，分别用 168 到 1 的线性层预测，再对两路预测求和。 | 338 |
| [Informer，AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/17325) | [zhouhaoyi/Informer2020，29f2a739](https://github.com/zhouhaoyi/Informer2020/tree/29f2a739226a509202a092b464163da81fa74960) | 2 层编码器之间保留卷积蒸馏，1 层解码器。宽度 16，2 个头，前馈宽度 32，ProbSparse 采样因子 2，dropout 0.05。解码端输入最近 24 个已知值，再接 1 个零占位。 | 8,817 |
| [TimeMixer，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html) | [kwuking/TimeMixer，e2461058](https://github.com/kwuking/TimeMixer/tree/e24610583b36fdd8c76cc17a8df4e65759a5f460) | 步长 2 的均值池化形成 168、84、42 三个时间尺度。每层尺度归一化后，在 1 个 PDM 块内按 25 点滑动平均分解，季节项自细向粗混合，趋势项自粗向细混合。各尺度预测经 FMM 汇总并恢复原单位。宽度 8，前馈宽度 16，dropout 0.05。 | 80,800 |

作者代码和各自的 Apache 2.0 许可证保存在 `official/`。源码改动仅把作者仓库内的绝对导入改为包内导入。区域窗口的形状转换、解码器输入以及下述推理适配都位于 `other_models.py`，训练不依赖网络。若需要联网比对固定版本，在项目根目录运行 `python 实验/frontier_models/fetch_other_sources.py`。使用 `--restore` 可按同一提交重新生成这些副本。

每次优化器更新使用 512 条监督样本。为控制峰值内存，Informer 分 8 个大小为 64 的小批次累积梯度，TimeMixer 分 4 个大小为 128 的小批次累积梯度。Informer 蒸馏卷积中的 BatchNorm 因而使用 64 个样本计算当次训练统计量。

Informer 保留作者的数值卷积嵌入和相对窗口起点的正弦位置编码。日历嵌入在本任务返回零，TimeMixer 的日历标记也设为空，因此三个回归器都只利用本区历史不可用率。Informer 的作者实现每次调用 ProbSparse 都会重新抽取候选键。训练沿用该行为，验证和测试的每一批固定使用同一 CPU 随机种子 1248 抽样，随后还原随机数状态。这样同一条历史重复提交时会使用相同的候选键，也不会因评估次数不同改变接下来的训练抽样。

本地用 PyTorch 2.14.1 在 512 条真实训练窗口上分别执行前向、均方误差反向传播和有限梯度检查。在另一组相同输入、权重、适配及采样条件下，三组输出与从原仓库直接导入相应模型得到的结果逐元素相同。对于 Informer，用同一批数据重复推理，预测值和推理前后的随机数状态均完全一致。在 32 条历史中反转批内顺序后还原，预测最大绝对差为 0；改为每批 3 条时最大绝对差约为 $2.4\times 10^{-7}$（CPU，float32）。

此处比较的是固定训练预算下，区域单变量历史对下一小时不可用率的预测能力。Informer 和 TimeMixer 采用上述紧凑配置，原论文中跨多个预测步长的成绩不能直接与之比较。用同一回归值作为预警分数时，预警排名还同时受到持续高位和首次越线两类区域的影响。

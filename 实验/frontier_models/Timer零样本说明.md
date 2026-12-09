# Timer 冻结权重的长窗口零样本参照

采用 Liu 等发表于 ICML 2024 的 Timer 与作者发布的 `Timer_forecast_1.0.ckpt`。模型共有 67,397,728 个参数。实验从头到尾冻结全部参数，以深圳各区域自身的历史不可用率为输入。训练与验证集均不用于选择 Timer 的权重、超参数或告警分数。[论文](https://arxiv.org/abs/2402.02368) · [作者预测实验配置](https://github.com/thuml/Large-Time-Series-Model/blob/1ff8d1afc073182e6d46022069ff32470ab47945/scripts/forecast/README.md) · [作者发布的检查点目录](https://drive.google.com/drive/folders/15oaiAl4OO5gFqZMJD2lOtX2fxHbpgcU8)

## 预测口径

每个测试样本对应目标小时 $t$ 和区域 $z$。取该区 $t-672$ 至 $t-1$ 的公开小时矩阵中的不可用率，形成 7 个连续的 96 小时输入块。作者模型按当前窗口做均值方差归一化，根据最后一个已观测块生成接下来 96 小时的预测并恢复不可用率尺度。以该预测块的第一项作为 $t$ 时的预测值和告警分数。预测窗口逐小时滚动，同一天后续时点可以使用截至该时刻的公开小时记录。作者配置中对应的输出切片是先选最后 96 项，再取首项。[作者测试代码](https://github.com/thuml/Large-Time-Series-Model/blob/1ff8d1afc073182e6d46022069ff32470ab47945/exp/exp_forecast.py)

测试覆盖 2023 年 1 月至 2 月的 389,400 个区域小时，沿用论文的标签、每日告警名额、区域排序和指标。Timer 属于预训练、672 小时历史的参照，监督式主实验使用 168 小时历史。两者的训练资源与输入长度均有差异。这里的零样本指未在本作业的 UrbanEV 样本上更新参数。UTSD 已公开的来源表中没有列出 UrbanEV，本实验未对预训练原始样本逐条去重。[UTSD 来源表](https://huggingface.co/datasets/thuml/UTSD#dataset-description)

## 源码和权重核验

`official_timer/` 包含作者仓库提交 `1ff8d1afc073182e6d46022069ff32470ab47945` 的 6 份模型依赖源码和 MIT 许可证。已逐一核对，文件字节与该提交完全一致。适配逻辑位于 `实验/timer_zeroshot.py`。[作者源码](https://github.com/thuml/Large-Time-Series-Model/tree/1ff8d1afc073182e6d46022069ff32470ab47945)

| 项目 | 校验值 |
|---|---|
| 作者发布的 `Timer_forecast_1.0.ckpt` | 829,413,457 字节，SHA-256 为 `51bb603d4bbb7940913173f994ab24b86c175ffa8858377e17949863dac57d57` |
| 提取后模型张量的摘要 | `4d42d46b3be31de74da809838c37da02933bc76b25fc6da5fdc784e2d3271e7d`，按键排序后依次校验参数名、数据类型、形状与数据字节；推理前重新校验 |

在作业根目录可运行下列命令。提取原 Lightning 检查点已在 CPU 的 PyTorch 2.10.0、NumPy 2.x 中验证。精简权重只需提取一次，可以传到离线计算节点。

```sh
curl -fL 'https://drive.usercontent.google.com/download?id=1iqeaFwIzAwQGafIB4sOrV1QeB3MkXIEp&export=download&confirm=t' -o Timer_forecast_1.0.ckpt
python 实验/timer_zeroshot.py prepare Timer_forecast_1.0.ckpt Timer_forecast_1.0_weights.pt
python 实验/timer_zeroshot.py score --weights Timer_forecast_1.0_weights.pt --device cuda --batch-size 512
```

输出位于 `结果/timer_zeroshot/`。`test_predictions.npz` 中的 `score` 为 float32，索引按 `Panel.ids("test")` 排列。`run.json` 包含指标、权重摘要、测试期、软件与设备信息。CPU 核验覆盖测试首尾及跨区域、跨时点的 6 个样本，单条前向与批量前向所得下一小时预测的最大绝对误差为 0。

# PatchTST 与 iTransformer 的 UrbanEV 适配

| 模型 | 论文 | 作者源码 | 提交 | 许可证 |
|---|---|---|---|---|
| PatchTST | Nie 等，ICLR 2023，[A Time Series is Worth 64 Words](https://arxiv.org/abs/2211.14730) | [监督预测实现](https://github.com/yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised) | `204c21efe0b39603ad6e2ca640ef5896646ab1a9` | [Apache-2.0](official_patchtst/LICENSE) |
| iTransformer | Liu 等，ICLR 2024，[Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625) | [作者实现](https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124) | `c2426e68ca13f74aaec08045c5c724d8ad328124` | [MIT](official_itransformer/LICENSE) |

## 数据接口与模型配置

`patch_itrans.py` 直接实例化以上仓库中的 `Model`。两者均随机初始化，以 168 小时的历史不可用率预测下一小时。编码器均为 2 层，隐向量宽度 32，4 个注意力头，前馈层宽度 64，dropout 为 0.1。这是本实验固定的小型配置。输出是连续不可用率，可用于区域排序。

| 模型与输入 | 实现细节 | 总参数量（可训练） |
|---|---|---:|
| PatchTST，目标区 | 官方监督预测模型将单区序列按长度 16、步长 8 切块，末端复制填充后得到 21 块。使用共享展平线性头、RevIN、BatchNorm 和残差注意力。RevIN 使用窗口均值和方差，关闭仿射参数。 | 18,979（18,977） |
| iTransformer，目标区 | 将目标区的 168 小时历史嵌入为 1 个变量 token，每个注意力头的 softmax 在唯一 token 上恒为 1。编码器、前馈层和回归投影仍参与计算。 | 22,593（22,593） |
| iTransformer，275 区 | 将同一时刻各区的 168 小时历史嵌入为 275 个变量 token，允许各区历史通过全注意力交互。按区做历史窗口归一化，输出时恢复各区不可用率尺度。 | 22,593（22,593） |

单区输入张量为 `[批次,168]`，输出为 `[批次]`。多区输入为 `[批次,168,275]`，输出为 `[批次,275]`。两种 iTransformer 接收相同的变量投影与预测头结构，均不传入额外日期或区域标识。

## 源码核验与复现

`official_patchtst/`、`official_itransformer/` 包含模型所需的作者代码与许可证，可直接离线训练。获取脚本将作者的绝对模块导入改为包内相对导入，并将 FlashAttention 和 Reformer 独用的两个导入移入各自的执行分支。逐文件核对固定提交，或从固定提交恢复这两份源码，可在作业根目录执行以下命令。

```sh
python 实验/frontier_models/fetch_patch_itrans.py
python 实验/frontier_models/fetch_patch_itrans.py --restore
```

已在 CPU 上用 PyTorch 2.10.0 核对作者原始检出和离线适配版。两边严格加载同一份随机初始化权重，均使用 `eval()`。核验输入包含四个样本，其中一个区域窗口为常量。PatchTST 单区、iTransformer 单区和 iTransformer 275 区的逐元素最大绝对误差均为 0。另用随机批次验证了三种输入的训练前向和反向传播。

可在独立的核验环境中安装作者原始模块顶层导入所需的 `reformer-pytorch==1.4.4` 和 `einops`，并用对应提交的干净检出复核。以下命令从 `实验/` 下执行。

```sh
python -m frontier_models.check_patch_itrans PatchTST /path/to/PatchTST
python -m frontier_models.check_patch_itrans iTransformer /path/to/iTransformer
```

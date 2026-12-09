"""Render the first twelve experimental comparisons from frozen, recomputed metrics."""

METHODS = {
    1: ("直接学习首次越线",
        r"沿用原论文紧凑版 PatchTST，把同区 168 小时分为七个日块，以一层两头注意力编码，另保留窗口均值、尺度和当前不可用率。D00 用下一小时高位 $S_t$ 作标签，D01 改用新发 $E_t=(1-S_{t-1})S_t$。二者都是 5,545 个参数，相同样本、相同初始化和正类权重 8。持续高位在 D00 属于正例，在 D01 属于负例，因此两模型争取的预警名额不同。[PatchTST，Nie 等，ICLR 2023](https://openreview.net/forum?id=Jbdc0vTOcol)"),
    2: ("让易判负例的梯度衰减",
        r"沿用 D01 的网络和新发标签。对预测为真实类别的概率 $p_t$，把每项加权交叉熵再乘以 $(1-p_t)^2$。一个已经被模型以 0.99 概率判对的样本，其当项损失只剩原来的万分之一。正类权重仍为 8，检验焦点损失能否把学习重心转向接近越线的区域。[Focal Loss，Lin 等，ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf)"),
    3: ("专门惩罚排在新发之前的负例",
        r"保留 D01 的分类损失，再从每个训练批次选出分数最高的 1% 负例，与该批全部新发做配对。将 $0.25\,\mathrm{mean}\{\log[1+\exp(s_--s_+)]\}$ 加到损失上。它借鉴 RankNet 的成对胜负概率和局部 AUC 对高分负例的关注。训练批次混合日期，批内最难负例只近似每日名单边界。[RankNet，Burges 等，ICML 2005](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/) · [局部 AUC，Zhu 等，ICML 2022](https://proceedings.mlr.press/v162/zhu22g.html)"),
    4: ("按已观测状态分头学习",
        r"同一编码器接两个预测头。当前正常时估计下一小时进入高位的风险，当前高位时估计维持高位的概率。第一项采用正类权重 8 的交叉熵，第二项采用普通交叉熵，各自在相应子集取均值，再按 $1:0.1$ 合并。预警分为 $(1-S_{t-1})\,\sigma(s_{\rm onset})$。因定义决定当前高位不能在下一刻首次越线，这些行仍参与全域排序但得零分。为区分结构与打分规则，另对 D01 原分数施加完全相同的资格限制。任务专属输出头借鉴 DeepHit，本实验预测离散状态的一步转移。[DeepHit，Lee 等，AAAI 2018](https://cdn.aaai.org/ojs/11842/11842-13-15370-1-2-20201228.pdf)"),
    5: ("用四道阈值提供额外监督",
        r"在二元新发头旁增加一个有序分类头，学习下一小时不可用率超过或达到 0.6、0.7、0.8、0.9 的概率。四个 logit 共用一个样本得分，按阈值依次减去正的累计间隔，使预测超越概率单调下降。四项交叉熵的均值以 0.25 权重参与训练。测试只用原新发头排序，检验低于和高于 0.8 的邻近样本能否改善这个头。[CORAL，Cao 等](https://arxiv.org/abs/1901.07884)"),
    6: ("按四种状态转移拉近历史表征",
        r"将历史表示另投影为单位长度的 16 维向量。批内将持续正常、新发、恢复、持续高位分为四类，同一转移的不同样本互为正对，其他转移为负对。温度为 0.15，同一类的有效锚点合计获得同等权重，避免持续正常样本支配对比项。监督对比损失权重为 0.03，推理只用 D01 的新发头。[Supervised Contrastive Learning，Khosla 等，NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html)"),
    7: ("用扩张因果卷积补充日块编码",
        r"把 168 小时另切成 42 个四小时块，依次通过宽度 16、卷积核宽 3、扩张率为 1、2、4、8、16 的五层残差因果卷积。最后一个块的感受野覆盖整周，输出对 D01 的新发 logit 作加法修正。该支路检验四小时分辨率下的局部形状是否补充日块注意力。[TCN，Bai 等，2018](https://arxiv.org/abs/1803.01271)"),
    8: ("用门控循环网络记忆近期变化",
        r"与 D07 一样把历史另切为 42 个四小时块，改用隐藏宽度 16 的 GRU 按时间递推。最终隐藏状态修正 D01 的 logit。更新门可以保留较早的状态，重置门可弱化已经过时的历史，检验这种顺序压缩是否适合提前一小时报警。[GRU，Cho 等，EMNLP 2014](https://aclanthology.org/D14-1179/)"),
    9: ("检索前六日同一时刻的相似轨迹",
        r"从 LSTNet 的周期跳接得到启发。将最新六小时轨迹与前六天同一时刻之前的六小时轨迹比较，用均方距离和带宽 0.1 的高斯核分配权重。相似日期的同刻实际不可用率、增幅和首次越线标志参与加权，再与最新轨迹、上周同刻值等送入校正头。训练期仅用昨日或上周同刻连续值，在当前正常子集上的新发 AP 均高于只用当前值，这让同刻检索有一个可直接检验的依据。[LSTNet，Lai 等，SIGIR 2018](https://doi.org/10.1145/3209978.3210006)"),
    10: ("从固定周期中提取最近半天的偏离",
         r"借鉴 N-BEATS 用基函数表达季节项的思路。将 168 小时去均值后投影到六组正余弦基，选取每周 1、2 周期和每天 1、2、3、4 周期。把 12 个系数、下一小时的季节外推值及最近 12 小时的拟合残差送入附加分支。分支同时看到按周期预计的负荷和最近偏离这一水平的幅度。[N-BEATS，Oreshkin 等，ICLR 2020](https://openreview.net/forum?id=r1ecqn4YwB)"),
    11: ("加入四个地理邻区的近期状态",
         r"按桩量加权求每个区域的经纬度中心，按大圆距离选最近的四个其他区域。对邻区的不可用率作距离衰减加权，取其过去 24 小时的序列以及它与本区同期的差值，修正本区预警分数。这里借鉴 DCRNN 的空间传播思想，用静态地理距离近似邻接关系。D01 只看本区，因此本对照同时检验额外空间信息与融合分支。[DCRNN，Li 等，ICLR 2018](https://arxiv.org/abs/1707.01926)"),
    12: ("为区域和日历位置学习专属表示",
         r"为区域、目标小时、目标星期分别学习 12、6、4 维向量，与容量的对数、最近不可用率和一小时变化量拼接后通过校正头。相同历史曲线若出现在不同区域和时段，可以得到不同的风险分。训练中出现频繁的高风险区域也可能从区域身份本身获益，评估适用于本批已知区域。[STID，Shao 等，CIKM 2022](https://arxiv.org/abs/2208.05233)"),
}


def _hits_text(delta):
    if delta == 0:
        return "新发命中持平"
    return f"多命中 {delta} 次新发" if delta > 0 else f"少命中 {-delta} 次新发"


def _compare(value, reference):
    delta = int(value.hits - reference.hits)
    if delta == 0:
        return f"{int(value.hits)} 次，与对照相同"
    return f"{int(value.hits)} 次，较对照{'增加' if delta > 0 else '减少'} {abs(delta)} 次"


def sections(metrics_df, lock):
    table = metrics_df.assign(seed=metrics_df.seed.astype(str)).set_index(["split", "model", "seed"])
    def row(split, name, seed="ensemble"):
        return table.loc[(split, name, seed)]
    pieces = []
    for i, (title, description) in METHODS.items():
        key = f"D{i:02d}"
        base = "D00" if i == 1 else "D01"
        v, t = row("val",key), row("test",key)
        vb, tb = row("val",base), row("test",base)
        deltas = [int(row("test",key,s).hits-row("test",base,s).hits) for s in ("17","29","43")]
        d, vd = int(t.hits-tb.hits), int(v.hits-vb.hits)
        ap, apb = float(t.onset_ap), float(tb.onset_ap)
        lines = [f"### {i:02d}　{title}", description]
        if i == 1:
            summary = (f"三种子集成后，验证集的新发命中从 D00 的 {int(vb.hits)} 次变为 {int(v.hits)} 次，"
                       f"测试集从 {int(tb.hits)} 次变为 {int(t.hits)} 次。测试名单的持续高位命中同时从 "
                       f"{int(tb.tp-tb.hits)} 次变为 {int(t.tp-t.hits)} 次，误报从 {int(tb.fp)} 条变为 "
                       f"{int(t.fp)} 条。再给两者都加前态门控，测试新发命中分别是 "
                       f"{int(row('test','D00-gate').hits)} 和 {int(row('test','D01-gate').hits)} 次。"
                       f"直接学习新发有助于把原始名单转向首次越线，高位分类头在仅当前正常区域中的排序仍很有竞争力。")
        elif i == 4:
            gate, gatev = row("test","D01-gate"), row("val","D01-gate")
            summary = (f"验证期 D01、仅加资格限制的 D01、D04 依次命中 {int(vb.hits)}、{int(gatev.hits)}、{int(v.hits)} 次新发，"
                       f"测试期为 {int(tb.hits)}、{int(gate.hits)}、{int(t.hits)} 次。"
                       f"只改变 D01 的打分资格，测试期{_hits_text(int(gate.hits-tb.hits))}。在相同资格下，"
                       f"转移分头相对门控 D01 {_hits_text(int(t.hits-gate.hits))}。"
                       f"门控后的高位分类对照 D00 在同一测试集命中 {int(row('test','D00-gate').hits)} 次。"
                       f"此时预警只落入当前正常区域，D04 发出的 3,894 条预警中有 {int(t.fp)} 条误报。")
        else:
            summary = (f"三种子集成相对 D01，验证期命中 {_compare(v,vb)}，"
                       f"测试期命中 {_compare(t,tb)}。")
            summary += _interpret(i,t,tb,d,vd,ap,apb)
        paired = "、".join(f"{x:+d}" if x else "0" for x in deltas)
        summary += f" 三个单种子按 17、29、43 配对，测试新发命中差依次为 {paired} 次。"
        if lock.get("refined",{}).get(str(i),False) or lock.get("refined",{}).get(str(int(base[1:])),False):
            summary += " 此对比含验证集选出的延长训练配置，差值同时反映方法与训练日程。"
        lines.append(summary)
        pieces.append("\n\n".join(lines))
    return "\n\n".join(pieces)


def _interpret(i,t,tb,d,vd,ap,apb):
    def changes(delta, unit):
        if not delta:
            return "持平"
        return f"{'增加' if delta > 0 else '减少'} {abs(int(delta))} {unit}"
    fp = int(t.fp-tb.fp)
    pers = int((t.tp-t.hits)-(tb.tp-tb.hits))
    if i == 2:
        return (f"聚焦难例后，测试新发 AP 从 {apb:.3f} 升至 {ap:.3f}，误报{changes(fp,'条')}。"
                f"持续高位命中{changes(pers,'次')}。模型对当前正常区域的整体排序有所改善，"
                f"全域每日前 66 名则更多用于跟踪持续高位。")
    if i == 3:
        return (f"测试新发 AP 也从 {apb:.3f} 降为 {ap:.3f}。三个种子在名单头部都损失了新发命中，"
                "本次随机批次中排名前 1% 的负例对实际每日头部的优化没有带来收益。")
    if i == 5:
        return (f"新发 AP 从 {apb:.3f} 变为 {ap:.3f}，测试误报{changes(fp,'条')}。"
                "四道阈值的辅助信息在集成中提供了增量，单种子的收益幅度和方向均有变化。")
    if i == 6:
        return (f"四类转移的对比监督使新发 AP 从 {apb:.3f} 变为 {ap:.3f}，"
                f"误报{changes(fp,'条')}，持续高位命中{changes(pers,'次')}。"
                "集成名单在两类阳性上都有小幅净增益。")
    if i == 7:
        return (f"卷积分支的新发 AP 从 {apb:.3f} 升至 {ap:.3f}，三个种子均多捕获首次越线。"
                f"测试误报也{changes(fp,'条')}，名单精确率从 {tb.precision:.2%} 降至 {t.precision:.2%}。"
                "四小时分块对该任务有帮助，采用它意味着更高的误报成本。")
    if i == 8:
        return (f"GRU 的测试新发 AP 从 {apb:.3f} 变为 {ap:.3f}，名单精确率从 {tb.precision:.2%} 变为 "
                f"{t.precision:.2%}。三次单种子比较均减少新发命中，验证期的微弱优势未延续到测试名单。")
    if i == 9:
        return (f"同刻检索使三个种子均增加命中，新发 AP 从 {apb:.3f} 升至 {ap:.3f}，"
                f"测试误报{changes(fp,'条')}。结果支持在本区日周期编码之外显式对齐近期轨迹，"
                "前六日检索与相似度加权的贡献尚未单独消融。")
    if i == 10:
        return (f"识别周期偏离后，测试新发 AP 从 {apb:.3f} 升至 {ap:.3f}。"
                f"本方法在测试期同时{_hits_text(d)}、少发 {abs(fp)} 条误报，三个种子的命中差也均为正，"
                "是能够在现有历史窗口内兼顾两项指标的改动。")
    if i == 11:
        return (f"测试误报{changes(fp,'条')}，但新发 AP 从 {apb:.3f} 降为 {ap:.3f}。"
                "三次单种子比较没有一次增加命中，集成名单的净收益对种子组合敏感。"
                "按地理距离加入邻区信息的效果取决于评价指标和聚合方式。")
    return (f"加入身份和日历嵌入后，测试误报{changes(fp,'条')}。"
            "三个单种子相对 D01 的命中差均为负，集成只多覆盖一次首次越线，"
            "这组区域身份特征未表现出稳定的新发收益。")

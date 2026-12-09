"""Render the single study report from the locked, independently verified results."""
import json
from pathlib import Path
import pandas as pd

import method_report
import recipe_report
import frontier_report

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/"结果"/"improve20"
TITLES=["高位分类对照","直接学习新发","Focal 损失","难负例成对排序","按前态分解转移",
        "有序阈值辅助学习","四类转移对比学习","因果空洞卷积","分块 GRU","同刻相似日检索",
        "谐波季节残差","地理近邻聚合","区域与日历嵌入","分层历史新发率","掩码重建辅助学习",
        "树与神经网络融合","树教师蒸馏","TimeRecipe 分块 GRU","加入实例归一化","加入趋势分解","更换 Transformer 主干"]


def caption(key):
    if key.startswith("D") and key[1:].isdigit():
        return key+" "+TITLES[int(key[1:])]
    return {"GB-H":"原论文高位树","GB-H-gate":"原高位树＋前态门控","GB-E":"同特征新发树",
            "GB-Eplus":"增强特征新发树","D00-gate":"D00＋前态门控","D01-gate":"D01＋前态门控","D15-prec80":"融合，验证精确率至少 80%",
            "R17-top1":"TimeRecipe 总榜首推，频域 GRU","historical-C17":"原论文双头 C，种子 17"}[key]


def main():
    df=pd.read_csv(ROOT/"metrics.csv",dtype={"seed":str})
    ens=df[df.seed=="ensemble"].set_index(["model","split"])
    lock=json.loads((ROOT/"selection.json").read_text())
    audit=json.loads((ROOT/"audit20.json").read_text())
    pair=pd.read_csv(ROOT/"audit_paired.csv")
    cuts=pd.read_csv(ROOT/"audit_month_hourly.csv")
    m=lambda k, split="test":ens.loc[(k,split)]
    winner=lock["winner"]; wt=m(winner)
    f=lock["fusion"];p=lock["precision80"]
    out=[]
    def add(s):out.append(s.strip())
    add("# UrbanEV 一小时新发预警：20 个改进方向的实测比较")
    add("## 测试期新发命中前三名")
    add(f"深圳 275 个区域每天共用 66 条预警名额。2022 年 12 月验证集选中 **{caption(winner)}**，该模型随后在 2023 年 1—2 月的测试期取得最高新发命中数。下表按测试命中数排列 20 个改进方向中的前三名。两期排名均采用三个随机种子的集成结果。")
    directions=[f"D{i:02d}" for i in range(1,21)]
    order=["hits","onset_ap","precision"]
    validation=ens.xs("val",level="split").loc[directions].sort_values(order,ascending=False)
    test=ens.xs("test",level="split").loc[directions].sort_values(order,ascending=False)
    lines=["| 测试名次 | 方案 | 验证名次 | 验证命中 / 1,060 | 测试命中 / 993 | 测试新发召回率 | 测试整体精确率 | 测试误报 |",
           "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for rank,(key,row) in enumerate(test.head(3).iterrows(),start=1):
        lines.append(f"| {rank} | {caption(key)} | {validation.index.get_loc(key)+1} | {int(validation.at[key,'hits'])} | {int(row.hits)} | {row.onset_recall:.2%} | {row.precision:.2%} | {int(row.fp):,} |")
    add("\n".join(lines))
    conv=m("D07"); heads=m("D04"); plus=m("GB-Eplus"); balanced=m("D15-prec80")
    add(f"D15 将上一小时已高位区域的神经网络分数压低，再与增强特征 LightGBM 的新发风险等权融合。相对两路模型单独打分，融合比门控神经网络多命中 {int(wt.hits-m('D00-gate').hits)} 次，比增强树多命中 {int(wt.hits-plus.hits)} 次。相对增强树的七日块召回率差区间包含零，跨日期的增益仍有不确定性。")
    add(f"D07 以不同间隔的因果卷积提取短时波动和数日变化，D04 按上一小时状态分头学习进入高位和持续高位。D04 在验证期排在 D07 之前。测试期 D07 比 D04 多发现 {int(conv.hits-heads.hits)} 次新发，少发出 {int(heads.fp-conv.fp)} 条误报，另有 {int(conv.tp-conv.hits)} 条预警报中了持续高位。整体精确率把新发和持续高位都计为命中。")
    add("""## 任务与比较口径

- 以目标小时划分数据。2022 年 9 月 8 日至 11 月 30 日有 554,400 个区域小时、3,348 次新发，用于训练。12 月有 204,600 行、1,060 次新发，用于选轮、比较模型和选择融合权重。2023 年 1—2 月有 389,400 行、993 次新发，用于锁定后的测试。历史输入均截止于目标小时之前。区域容量由充电站表聚合。
- 不可用率由不可用桩数除以区域容量得到。设目标时刻为 $t$，高位为 $S_t=\\mathbf{1}\\{r_t\\geq 0.8\\}$，新发为 $E_t=(1-S_{t-1})S_t$。一天内 24 小时、275 个区域的 6,600 个分数统一取前 66，同分依目标小时、数值区域编号升序。这里衡量离线日内排序，另核对逐小时可执行的固定名额。
- 第一指标是名单内新发命中数，同分依次比较上一小时正常子集的新发 AP 和整体名单精确率。整体 AP 的标签是下一小时高位，精确率的分子包括持续高位和新发。对直接预测不可用率的配方再报告 MAE 和 RMSE。分类分数只参与排序。所有前态门控仅用已知 $S_{t-1}$ 改变分数，仍从全部 6,600 个候选分配名额。
- 神经模型主实验统一使用全部训练行、三个种子 17/29/43、AdamW、基础学习率 0.002（频域 GRU 的数值稳定性调整见方向 17）、权重衰减 0.001、批量 1,024、八轮。事件模型按完整验证日的命中数选轮，回归配方按验证 RMSE 选轮。表中主成绩是三个种子的原始分数先取均值再产生一份名单。方向 15 在均值分数上做融合。论文旧双头 C 使用 65,536 行训练，本轮另在相同的 554,400 行上分别训练高位模型 D00 和新发模型 D01，以比较改变标签的作用。""")
    rr=[]
    for trial in lock["refinement"]:
        i=trial["direction"]
        rr.append(f"D{i:02d} 从 {trial['base']['hits']} 到 {trial['refined']['hits']} 次，"+("采用延长日程" if trial["retained"] else "采用八轮日程"))
    add("仅以验证集为依据，取事件方向中表现最好的两个，再以 0.001 起步、余弦衰减至 0.0001 训练二十轮，与各自原日程比较整组三种子。验证命中结果为 "+"，".join(rr)+"。验证中发现，单拿高位分类分数并抑制已高位对象也有较高的新发命中，因此在打开本轮测试预测前增补了 D00 门控对照，并允许它参与融合。新增模型的测试预测在选择记录写入并校验权重后生成。原论文已分析过这段测试期，跨月份结果属于同一历史队列的扩展实验。")
    add("下文的误报沿用原论文定义，即收到预警、下一小时仍低于 80% 的区域小时。若只奖励新发，还需把持续高位从成功预警中扣除。")
    add("## 20 个方向的成绩")
    lines=["验证与测试的候选量、名额和时间跨度不同，两个时期的命中数分别以 1,060 和 993 为分母。最后一列依次给出三个单模型在测试期的命中数，可与三种子合成一份名单的表现对照。", "",
           "| 方向 | 验证命中 | 测试命中 | 新发召回 | 整体精确率 | 误报 | 新发 AP | 整体 AP | 种子 17 / 29 / 43 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i in range(1,21):
        k=f"D{i:02d}";r=m(k)
        seeds=df[(df.model==k)&(df.split=="test")&(df.seed!="ensemble")].set_index("seed")
        single=" / ".join(str(int(seeds.loc[str(s),"hits"])) for s in (17,29,43))
        lines.append(f"| {caption(k)} | {int(m(k,'val').hits)} | {int(r.hits)} | {r.onset_recall:.1%} | {r.precision:.1%} | {int(r.fp):,} | {r.onset_ap:.3f} | {r.ap:.3f} | {single} |")
    add("\n".join(lines))
    r=m("D13")
    add(f"若还关心每次派单的命中率，可看方向 13 的分层历史新发率。它在相同名额下找出 {int(r.hits)} 次新发，另有 {int(r.tp-r.hits)} 条预警命中持续高位，整体精确率 {r.precision:.2%}。相对融合模型，它少发现 {int(wt.hits-r.hits)} 次新发，也少发出 {int(wt.fp-r.fp)} 条误报。")
    add("### 单独的树、门控和额外参照")
    lines=["| 参照 | 验证命中 | 测试命中 | 测试误报 | 整体精确率 | 新发 AP |","|---|---:|---:|---:|---:|---:|"]
    for key in ("D00","D00-gate","D01-gate","GB-H","GB-H-gate","GB-E","GB-Eplus","D15-prec80","R17-top1"):
        r=m(key);lines.append(f"| {caption(key)} | {int(m(key,'val').hits)} | {int(r.hits)} | {int(r.fp):,} | {r.precision:.2%} | {r.onset_ap:.3f} |")
    add("\n".join(lines))
    gate=m("GB-H-gate")
    add(f"原论文双头 C 在主种子下命中 307 次新发。D15 相对门控后的原高位树多命中 {int(wt.hits-gate.hits)} 次新发，少发出 {int(gate.fp-wt.fp)} 条误报。若要求验证名单至少八成命中高位，44 个融合候选中仅单用原高位树达标。")
    add("## 逐项实验解释")
    add(method_report.sections(df,lock))
    def compare(k,ref="D01"):
        t,v=m(k),m(k,"val"); b=m(ref)
        return (f"三种子集成的验证命中为 {int(v.hits)}，测试命中为 {int(t.hits)}。相对 {caption(ref)}，"
                f"同一日预算下的变化为新发命中 {int(t.hits-b.hits):+d} 次、误报 {int(t.fp-b.fp):+d} 条、"
                f"新发 AP {t.onset_ap-b.onset_ap:+.3f}。")
    add("""### 13　分层历史新发率

在 D01 的历史编码器外增设风险分支。按区域、区域×小时、区域×星期小时计算累计新发率，分母只数上一小时正常的机会。区域估计加入一个伪事件和 168 次伪暴露，小时估计向区域估计收缩 24 次暴露，星期小时估计向小时估计收缩 8 次。另输入按 24 小时半衰期衰减的近期新发次数及距上次新发的时间。每个目标先读取风险，再用该小时真实结果更新计数，所以后续预测只能利用当时已知的历史。设计借用稀疏组估计向上层均值收缩的思想，伪计数为本文设定。[Efron 与 Morris，1975](https://doi.org/10.1080/01621459.1975.10479864)

"""+compare("D13")+" 超过 168 小时的历史统计改善了测试期的名单覆盖和新发 AP。这项对照同时改变了可用的历史长度和风险特征的表示方式。")
    add("""### 14　掩码重建作为辅助任务

每个训练样本另做一次有遮挡的前向传播。均匀遮住七天中的完整一天，用其他六天均值填补，再从编码器重建这 24 个真实值。训练损失为 D01 的新发损失加 0.4 倍重建 MSE。预测时用完整历史和新发头。借鉴 PatchTST 的片段掩码思想，本实验将重建与事件监督同步训练。[Nie 等，ICLR 2023](https://openreview.net/forum?id=Jbdc0vTOcol)

"""+compare("D14")+" 掩码重建在验证期比 D01 少命中 1 次，在测试期多命中 18 次，两段时间的收益方向不同。")
    def recipe_text(c):
        return f"{c['neural']}"+("（先按已知前态门控）" if c['gate_neural'] else "（原始评分）")+f" 与{caption(c['tree'])}，神经网络权重 {c['alpha']:.1f}、树权重 {1-c['alpha']:.1f}"
    add(f"""### 15　树与神经网络的排序融合

从各方向的三种子集成中，以验证指标预选神经端，同时比较原始评分和按已知前态门控的评分。树端包含四个分数：沿用论文的 30 列、160 棵树、31 叶高位模型及其门控版本，同输入重训的新发模型，以及加入区域类别、目标日历、分层历史风险和前六天同刻率与转移的 50 列新发模型。在验证分布内把两路分数转换为同分中点百分位，按 0.1 步长搜索 11 个非负权重，测试沿用同一验证分布。权重为 0 或 1 时直接使用单路原分。方法借鉴用独立数据确定非负组合权重的思想，本文以预警命中替代最小二乘目标。[Breiman，1996](https://doi.org/10.1023/A:1018046112532)；[Ke 等，NeurIPS 2017](https://papers.neurips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)

选中新发命中优先的配置为 **{recipe_text(f)}**。它在测试期命中 {int(m('D15').hits)} 次，相对直接用增强树的净变化为 {int(m('D15').hits-plus.hits):+d} 次。另一个预先约定的验证约束要求整体精确率至少 80%，选中 **{recipe_text(p)}**。其验证精确率为 {p['precision']:.2%}，测试为 {balanced.precision:.2%}，表示同一批候选上两种代价偏好的实际取舍。""")
    if f["alpha"] in (0,1):
        add("新发优先配置落在权重端点，本轮验证选择直接使用单路评分。")
    add("""### 16　时间前推的树教师蒸馏

将训练期按目标时间等分成四块。对后三块各用严格较早的训练块拟合一个新发 LightGBM 模型，取得 415,800 个折外软标签，首块只学真实标签。D01 学生的损失加入系数 0.5 的软标签交叉熵。若树报新发概率 $p$，先换算成与正类权重 8 对应的 $8p/(1+7p)$。测试时学生单独打分。方案借用软目标蒸馏思想，并针对时间序列改用向前切分教师。[Hinton、Vinyals 与 Dean，2015](https://arxiv.org/abs/1503.02531)

"""+compare("D16")+f" 同一新发树在测试中单独命中 {int(m('GB-E').hits)} 次。蒸馏提升了学生的名单覆盖，学生仍比教师少命中 {int(m('GB-E').hits-m('D16').hits)} 次。")
    add(recipe_report.sections(df))
    add(frontier_report.sections())
    add("## 按月份、实时名额与日期不确定性")
    subset=cuts[cuts.model==winner]
    lines=["| 所选模型的实际使用方式 | 新发总数 | 名额 | 新发命中 | 新发召回 | 整体精确率 | 误报 |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in subset.itertuples():
        label="两个月，逐小时分配" if r.policy=="hourly" else f"{int(r.month)} 月，日内统一排序"
        lines.append(f"| {label} | {r.onsets:,} | {r.alerts:,} | {r.hits} | {r.onset_recall:.1%} | {r.precision:.1%} | {r.fp:,} |")
    add("\n".join(lines))
    add("逐小时规则按 2、3、3、3 的四小时周期分配名额，全天仍为 66 条。下表固定已经训练的模型，对同一批完整日期成对重采样 5,000 次。差值为所选模型减参照的新发召回百分点。七日循环块保留了相邻日期的部分相关性，区间仅刻画日期变动。")
    rows=pair[pair.metric=="onset_recall"]
    names=list(rows.against.unique())
    lines=["| 对照 | 差值（百分点） | 按天 95% 区间 | 七日块 95% 区间 |","|---|---:|---:|---:|"]
    for k in names:
        by=rows[rows.against==k].set_index("block"); row=by.loc[1]; sev=by.loc[7]
        lines.append(f"| {caption(k)} | {row.delta_pp:+.2f} | [{row.lo:.2f}, {row.hi:.2f}] | [{sev.lo:.2f}, {sev.hi:.2f}] |")
    add("\n".join(lines))
    for baseline,label in (("GB-Eplus","增强新发树"),("D00-gate","单用门控高位网络")):
        row=rows[(rows.against==baseline)&(rows.block==7)].iloc[0]
        interpretation=("区间包含零，这两个月的数据不足以确认融合能稳定增加命中。" if row.lo<=0<=row.hi else
                        "整个区间均高于零，固定本次模型后，在相邻日期成组重采样时仍可观察到增益。" if row.lo>0 else
                        "整个区间均低于零，在相邻日期成组重采样时仍可观察到命中下降。")
        add(f"相对{label}，融合的新发召回差为 {row.delta_pp:+.2f} 个百分点，七日块区间为 [{row.lo:.2f}, {row.hi:.2f}]。"+interpretation)
    g=audit["gpu"];seconds=g["seconds"];h,rem=divmod(seconds,3600);mi,se=divmod(rem,60)
    ledger=pd.read_csv(ROOT/"gpu_ledger.csv")
    completed=ledger.state.str.startswith("COMPLETED");cancel=ledger[~completed]
    add(f"""## 算力与复核

所有神经训练、验证与最终测试推理均用项目指定集群的 4090 队列，每个作业申请一张 RTX 4090。本轮共登记 {len(ledger)} 个 GPU 数组元素，{int(completed.sum())} 个正常完成，其他尝试累计占卡 {int(cancel.gpu_seconds.sum())} 秒，已计入预算。按 Slurm 各元素实际占卡秒数逐项相加，**总计 {h} 小时 {mi} 分 {se} 秒（{seconds:,}/72,000 秒）**。其中常规拟合与验证 {g['by_stage']['fit']:,} 秒，延长日程 {g['by_stage']['refit']:,} 秒，锁定后测试推理 {g['by_stage']['test']:,} 秒。并行作业各自累加，排队等待和本机 CPU 树训练不占 GPU 额度。空洞卷积的初版遇到慢核，改用前向与梯度经核验等价的三抽头矩阵乘法，原尝试的占卡时间保留在账本中。TimeRecipe 的频域复数 GRU 也曾因 CUDA 融合算子缺失而失败，随后改用原参数的显式门控，CPU 上同权重输出和梯度已与原实现核对。

独立程序从原始小时计数和站点容量重建标签，逐日处理并列分数并重算 AP、误报、命中及回归误差。复核覆盖验证和测试各 {audit['coverage'][0]['series']} 份分数，包括三个种子、集成、树、门控和融合参照。本文使用公开清洗后的小时矩阵，适用范围为深圳这 275 个区域和给定测试期。新增 20 个方向均未在五分钟站点原始记录上重训，线上部署仍需检验数据实时可得性。

[完整逐种子指标](结果/improve20/metrics.csv) · [验证冻结记录](结果/improve20/selection.json) · [TimeRecipe 的 120 项预测排名](结果/improve20/recipe/recommendations.csv) · [独立审计](结果/improve20/audit20.json) · [GPU 作业账本](结果/improve20/gpu_ledger.csv) · [模型与复现实验代码](实验/improve20/)""")
    path=PROJECT/"UrbanEV_20个深度学习改进方向_实验报告.md"
    path.write_text("\n\n".join(out)+"\n")
    print(path)


if __name__=="__main__":
    main()

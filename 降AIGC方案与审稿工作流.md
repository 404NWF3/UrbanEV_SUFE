# 降 AIGC 与学术准确性审稿工作流

本文档说明论文降 AIGC 所使用的 GitHub 技能（skill）项目、本地架构与完整工作流。不记录论文具体数据、实验结果、检测报告统计与课程、作业来源信息。

---

## 1. 使用的 GitHub 技能（skill）项目

本工作流依赖以下安装于本机 `%USERPROFILE%\.trae-cn\skills\` 的开源技能，按审稿角色分别调用：

| 技能 | 用途 | GitHub 项目 |
|---|---|---|
| `aigc-reduce` | 降 AIGC 主技能：扫描定位、确定性替换、句子级重构、Anti-AI 审计与受保护片段；提供 `scripts/aigc_scan.py` | https://github.com/xiaofenggan01/aigc-reduce |
| `humanizer` | AI 写作痕迹识别方法论（A–E 分类、声音校准），源自 Wikipedia “Signs of AI writing” | https://github.com/blader/humanizer |
| `humanizer-zh` | 中文改写与 AI 味检查（中文分类、检查点与示例） | https://github.com/op7418/Humanizer-zh |
| `humanizer-zh-academic` | 中文学术写作降 AIGC 专项（检测并修复典型 AI 模板模式） | https://github.com/redbaronyyyyy-eng/humanizer-zh-academic |
| `skill-thesis-writer` | 学位论文写作规范、GB/T 7714 参考文献、统计表与三线表、降 AI 味 | https://github.com/yanlin-cheng/skill-thesis-writer |
| `anti-defensive-writing` | 防御性写作检查（中英文两版，规则见 `skills/anti-defensive-writing/SKILL.md`） | https://github.com/Adkid-Zephyr/anti-defensive-writing-Skill |
| `research-writing-skill` | 学术论证链、证据与结论匹配、方法交代检查（仓库子目录 `research-writing-skill/`） | https://github.com/zlanqing/codex-claude-academic-skills |

辅助来源：`aigc_scan.py` 的英文超高频词表参考 [berenslab/chatgpt-excess-words](https://github.com/berenslab/chatgpt-excess-words)：https://github.com/berenslab/chatgpt-excess-words 。

> 以上 7 个技能全部来自公开 GitHub 仓库，已逐个与本机已安装的 `SKILL.md` 做 SHA256 比对，内容一致。

### 1.1 部署前提

| 依赖 | 要求 | 验证命令 |
|---|---|---|
| 操作系统 | Windows 10/11 + PowerShell 5.1（Linux/macOS 需把路径与 `Select-String` 改成对应写法） | `$PSVersionTable.PSVersion` |
| Git | 用于克隆技能仓库；`git --version` 可用 | `git --version` |
| TeX | TeX Live（含 `xelatex`、`ctex`、`amsmath`/`amssymb`/`mathtools`、`booktabs`、`array`、`tabularx`、`graphicx`、`xcolor`、`fancyhdr`、`caption`、`float`、`fontspec`、`natbib`、`hyperref`、`fandol`、`tex-gyre` 字体） | `xelatex --version` |
| Python | 3.10 及以上（命令名可能为 `python` / `py -3` / `python3`），安装 PyMuPDF | `python -c "import pymupdf; print(pymupdf.__doc__)"` |
| Agent 平台 | 支持并行子代理与技能目录的客户端（本流程在 Trae 中验证，技能目录 `%USERPROFILE%\.trae-cn\skills\`） | 目录存在且含 `aigc-reduce\scripts\aigc_scan.py` |
| 论文源 | `output/pdf/main.tex` 与 `output/pdf/figures/`（`fig1/fig2/fig3/figA1/figA2/figmodel.pdf`） | 见第 3 节阶段 3 的干净目录编译 |

> 路径约定：文中 `<论文工作目录>` 需替换为实际绝对路径（如 `d:\城市充电`）；所有 PowerShell 命令默认从该目录根或 `output\pdf` 执行，命令块内已注明 `cd`。若换到没有自动技能加载的 Agent 客户端，可把七个技能仓库克隆到任意目录，并在对应角色中直接让其读取该目录下的 `SKILL.md`；`aigc_scan.py` 的调用路径相应替换即可。

安装 Python 依赖：

```powershell
python -m pip install pymupdf
```

### 1.2 安装/更新开源技能

```powershell
$skills = "$env:USERPROFILE\.trae-cn\skills"
New-Item -ItemType Directory -Force -Path $skills | Out-Null

git clone --depth 1 https://github.com/xiaofenggan01/aigc-reduce.git "$skills\aigc-reduce"
git clone --depth 1 https://github.com/blader/humanizer.git "$skills\humanizer"
git clone --depth 1 https://github.com/op7418/Humanizer-zh.git "$skills\humanizer-zh"
git clone --depth 1 https://github.com/redbaronyyyyy-eng/humanizer-zh-academic.git "$skills\humanizer-zh-academic"
git clone --depth 1 https://github.com/yanlin-cheng/skill-thesis-writer.git "$skills\skill-thesis-writer"

# anti-defensive-writing：SKILL.md 在仓库子目录 skills\anti-defensive-writing\
git clone --depth 1 https://github.com/Adkid-Zephyr/anti-defensive-writing-Skill.git "$env:TEMP\anti-defensive-writing-Skill"
Copy-Item "$env:TEMP\anti-defensive-writing-Skill\skills\anti-defensive-writing" "$skills\anti-defensive-writing" -Recurse

# research-writing-skill：SKILL.md 在仓库子目录 research-writing-skill\
git clone --depth 1 https://github.com/zlanqing/codex-claude-academic-skills.git "$env:TEMP\codex-claude-academic-skills"
Copy-Item "$env:TEMP\codex-claude-academic-skills\research-writing-skill" "$skills\research-writing-skill" -Recurse
```

前五个仓库的 `SKILL.md` 位于仓库根目录；`anti-defensive-writing` 与 `research-writing-skill` 位于各自仓库的子目录，已用上面的 `Copy-Item` 复制到技能目录并用上表名称命名。更新时重新克隆并覆盖即可。安装后逐项验收：

```powershell
$skills = "$env:USERPROFILE\.trae-cn\skills"
Test-Path "$skills\aigc-reduce\scripts\aigc_scan.py"          # True
Test-Path "$skills\anti-defensive-writing\SKILL.md"           # True
Test-Path "$skills\research-writing-skill\SKILL.md"           # True
python "$skills\aigc-reduce\scripts\aigc_scan.py" --help
```

本地论文工作目录中只放论文源文件与编译产物，不修改其他实验代码与数据：

| 项目 | 内容 |
|---|---|
| 论文源文件 | `output/pdf/main.tex` |
| 编译产物 | `output/pdf/main.pdf` |
| 检测报告目录 | `output/`（最新报告以 `免费_PDF打印版_AIGC检测报告_*.pdf` 命名） |
| 方法文档 | 本文件 |

编译产生的 aux/log/out/synctex 等临时文件在每轮结束后清理或恢复，保持工作区干净。

---

## 2. 本地架构

### 2.1 目录与工具链

```text
<论文工作目录>/
  output/
    pdf/
      main.tex              # 论文源文件（ctexart + xelatex，图表在 figures/）
      figures/              # 论文插图（fig1/fig2/fig3/figA1/figA2/figmodel.pdf）
      main.pdf              # 两遍 xelatex 编译产物
    *.pdf                   # 外部检测报告（每次重新上传后下载）
  降AIGC方案与审稿工作流.md

%TEMP%/                      # 工作区外临时目录，不污染论文目录
  main_*.tex                 # 每轮改写前后的快照（行号基准）
  main_prose_*.txt           # 剥离 LaTeX 后的纯正文
  report_parsed.txt          # 解析后的报告逐行文本（含颜色标签与 AI%）
  rev*.py / compress*.py     # 逐轮改写脚本（按需生成，不在仓库内）
  fix_*.py / polish*.py      # 审稿返修脚本（按需生成，不在仓库内）
  r0.jsonl ~ r8.jsonl        # 各审稿代理的 JSONL 输出

%USERPROFILE%/.trae-cn/skills/
  aigc-reduce/               # aigc-reduce：含 scripts/aigc_scan.py
  anti-defensive-writing/    # Adkid-Zephyr/anti-defensive-writing-Skill
  humanizer/                 # blader/humanizer
  humanizer-zh/              # op7418/Humanizer-zh
  humanizer-zh-academic/     # redbaronyyyyy-eng/humanizer-zh-academic
  research-writing-skill/    # zlanqing/codex-claude-academic-skills
  skill-thesis-writer/       # yanlin-cheng/skill-thesis-writer
```

- **排版**：xelatex 两遍编译，日志中检查 `Overfull`、`Underfull`、`Missing character`、`LaTeX Warning`、`^!`。
- **本地扫描**：`python "$env:USERPROFILE\.trae-cn\skills\aigc-reduce\scripts\aigc_scan.py" <prose.txt>`（脚本来自 `aigc-reduce` 仓库，只用标准库），扫描模板句、被动语态、句长突发性、段落长度对称、嵌套编号、冒号并列、口语化/破折号（降重过度预警）等维度；只作特征定位，不等同外部分数。
- **报告解析**：用 PyMuPDF 读取 PDF 的 span 颜色、字形框与 `get_drawings()` 彩色背景矩形，按 y 坐标把 `AI xx%` 标签与彩色文本行关联，得到各疑似块的文本与疑似度，再按关键词映射回 `main.tex` 的段、题注、表注。需 `pip install pymupdf`。
- **快照与回滚**：每轮改写前把 `main.tex` 复制为带轮次后缀的临时快照；审稿代理以快照行号为统一基准；改写脚本按精确字符串替换，失败可回退快照。
- **数值核验**：提取改前/改后的数字 token 多重集合并做差集；数据性数值（多位整数、小数、百分比）必须无增删；若仅出现拆句、分段或日期表述引入的个位结构数，需人工确认后再放行。

### 2.2 审稿代理架构

- 主代理负责：解析报告、改写、编译、扫描、汇总审稿 JSONL、逐条修复与复验。
- 审稿代理：R0–R8 共 9 个独立子代理，每轮均以**全新上下文**启动（不复用此前已判 pass 的旧会话），只读快照、禁止修改文件，只输出 JSONL。
- 判定标准：**零问题才 pass**；任何一处需要修改（即使 severity 为 low），summary 行必须为 fail。
- 修复后重新编译、重新提取正文、重新扫描，并再次并行启动 R0–R8，直至 9 个代理在最终快照上全部 `stance: pass`。

---

## 3. 工作流总览

```text
[0] 保存原稿与每轮快照（不改原稿）
        │
[1] 解析最新外部检测报告（总体/分级占比 + 全部高、中、低疑似块）
        │
[2] 固定受保护内容（数值、公式、引用、术语口径、结论边界）
        │
[3] 对疑似块做深度改写/压缩，保留事实、数字与限定
        │
[4] 编译 main.tex → main.pdf + 本地 aigc_scan + 数字/引用核验
        │
[5] 并行启动 R0–R8 九个独立审稿代理（全新上下文、严格零问题）
        │
[6] 汇总 JSONL（带 position/quote），逐条定位修复
        │
[7] 编译 → 复扫 → 复审，直到 9 个代理全部 stance=pass
        │
[8] 交付 main.tex / main.pdf，等用户重新上传检测平台验证或继续迭代
```

### 阶段 0：快照

- 改写前复制当前 `main.tex` 为快照（如 `main_<轮次>_orig.tex`），记录对应外部报告。
- 每轮改写后的稿子另存快照（如 `main_<轮次>f.tex`），最终快照与交付文件校验哈希一致。
- 临时编译产物恢复，不污染 Git 工作区。

### 阶段 1：报告解析

- 用 PyMuPDF 读取每页带颜色的 span 与背景矩形，按 y 坐标关联 `AI xx%` 标签，逐行整理疑似块的疑似度等级与文本；
- 报告首页的总体占比、高/中/低分级占比、不予检测占比与字数/段落数，用于前后对比；
- 用关键词把高、中、低疑似行映射到 `main.tex` 的具体段落、图注、表注或附录条目。

### 阶段 2：改写原则

- 先固定受保护片段：数值、公式与符号、`\cite` / `\ref` / `\hyperref` 交叉引用、术语口径、结论边界与必要限定；改写与审稿均不得改变。
- 针对报告标出的高、中、低疑似块整体重构，而非仅做同义词替换：
  - 长句改为完整书面句，删去教科书式铺陈与过渡套话；
  - 把“现象描述 + 解释 + 举例”改为直接陈述事实与结果；
  - 表格、图注、表注、附录段落同步压缩；
  - 保留所有数字、公式、引用和结论强度，不删必要限定；
  - 不采用口语化、网络词、破折号堆叠、碎句，不新增章节/实验/数据。
- 正文、图表题注、附录与结论都要覆盖；报告若新纳入附录，附录往往出现新的高疑似片段，只改正文主干效果有限。
- 每轮使用独立脚本记录改动，便于按轮回溯。

### 阶段 3：编译与一致性检查

```powershell
# 1) 编译（在论文目录）
cd <论文工作目录>\output\pdf
xelatex -interaction=nonstopmode -halt-on-error -jobname=main main.tex
xelatex -interaction=nonstopmode -halt-on-error -jobname=main main.tex

# 日志检查
Select-String -Path main.log -Pattern "Overfull|Underfull|Missing character|LaTeX Warning|^! "

# 2) 回到工作目录根，对提取出的纯正文运行 aigc-reduce 自带扫描器
cd <论文工作目录>
python "$env:USERPROFILE\.trae-cn\skills\aigc-reduce\scripts\aigc_scan.py" "$env:TEMP\main_prose.txt"
```

- 编译要求：0 warning / 0 overfull，页数与排版无异常；
- 本地扫描：模板句、口语化、破折号、对称段落等维度尽量清零，句长变异系数保持较高；
- 数字核验：与改前快照的纯正文比对数字 token；数据性数值必须无增删，拆句或分段引入的个位结构数（如日期、段数）人工确认后放行。
- 干净目录编译（验证脱离原环境可构建）：

```powershell
$dst = Join-Path $env:TEMP "deploy_test_pdf"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
Copy-Item <论文工作目录>\output\pdf\main.tex $dst
Copy-Item <论文工作目录>\output\pdf\figures $dst -Recurse
Set-Location $dst
xelatex -interaction=nonstopmode -halt-on-error -jobname=main main.tex
xelatex -interaction=nonstopmode -halt-on-error -jobname=main main.tex
Select-String -Path main.log -Pattern "Overfull|Underfull|Missing character|LaTeX Warning|^! "
Select-String -Path main.log -Pattern "Output written on main\.pdf"
```

### 阶段 4：九角色严格审稿

| 角色 | 关注点 | 技能/依据 |
|---|---|---|
| R0 语义保真 | 对照原稿与上一版，检查数字、口径、模型归属、限定条件、结论强度；检查删改是否丢失内容 | 原稿基准精读 |
| R1 术语与顺序 | 术语/缩写/符号/概念/数据是否先用后定义、前向引用、符号冲突、图表公式编号与 `\label` 对应 | 全文逐行 |
| R2 第一读者 | 第一次通读时的停顿、误解、回看、跳跃、指代缺失 | 通读体验 |
| R3 防御性写作 | 自我削弱、自贬、无谓让步、失败流水账；区分必要限定 | `anti-defensive-writing` |
| R4 学术写作 | 问题—缺口—方法—贡献链、证据与结论匹配、方法交代不足 | `research-writing-skill` |
| R5 论文规范 | 三线表/表注、公式符号统一、缩略语、摘要结论一致、交叉引用 | `skill-thesis-writer` |
| R6 AIGC 特征 | 实际运行 `aigc_scan.py` + 人工审模板句/对举/排比/口语/段落对称 | `aigc-reduce` |
| R7 humanizer | 英文/通用 AI 写作痕迹：对举、三连排比、残句、过度压缩、模板起笔 | `humanizer` |
| R8 humanizer-zh | 中文口语、模板化、空泛、缩略、重复 | `humanizer-zh` |

#### JSONL 输出约定

每行一条意见：

```json
{"agent":"R1","severity":"high|medium|low","type":"问题类型","position":"L行号 节/段/句 + 引文","line":123,"quote":"原文20-60字","issue":"问题依据","suggestion":"具体改法"}
```

最后一行汇总：

```json
{"agent":"R1","type":"summary","stance":"pass|fail","position":"全文","line":0,"quote":"","issue":"总评与发现数量","suggestion":""}
```

#### 审稿 Prompt 模板

```text
你是全新一轮严格审稿员（Rx，<角色>），此前未看过本论文。
被审快照：`<快照路径>`（行号以它为准）。
原稿基准：`<原稿快照路径>`（仅 R0 对照）。
严禁修改/新建文件。

任务：<角色检查范围，见上表>。
硬约束：不建议新增章节/实验/新数据；纯风格偏好不算问题；不得口语化、不得编造。

严格判定：pass 等于“零问题”。任何一处需修改（含 low）→ summary 行 stance 必须为 fail；完全没有才 pass。

输出：只输出 JSONL（无 markdown 代码块），每行：
{"agent":"Rx","severity":"high|medium|low","type":"...","position":"L行号 节/段/句 + 引文","line":整数,"quote":"原文20-60字","issue":"依据","suggestion":"改法"}
最后：
{"agent":"Rx","type":"summary","stance":"pass|fail","position":"全文","line":0,"quote":"","issue":"总评","suggestion":""}
```

#### 循环修复记录框架

1. 解析最新报告 → 深度改写全部标记块；
2. 第一轮 R0–R8 → 汇总意见并逐条修复；
3. 第二轮 R0–R8 → 集中修复压缩过度导致的残句/口语、术语简称与口径问题；
4. 再修复、再编译，直到最终快照上 R0–R8 全部 `stance: pass`。

---

## 4. 报告读法与常见问题

1. **颜色含义**：红色 ≥70%、橙色 60–70%、紫色 50–60% 为疑似片段；黑色为已检测但疑似度 <50% 的正文；灰色为“不予检测文字”（英文、公式、过短片段、标题等），不计分。免费打印版只给疑似片段上色，看起来像只检测了部分，实际是全文统计。
2. **页数不必对应**：报告页数与论文页数可不同，判断完整性看章节覆盖（摘要至附录、参考文献）与字数。
3. **不能只看高疑似块**：中、低疑似块与附录、题注、表注同样会影响总体分数，必须逐块覆盖。
4. **压缩不等于删信息**：可压缩解释性铺陈，但必须保留全部数值、口径与结论边界；压缩过度会产生残句与口语，触发审稿 fail。
5. **旧会话会变宽松**：复用此前已判 pass 的代理并放宽标准会产生假 pass；最终轮必须全新上下文 + 全文重读 + 零问题标准。
6. **改写必须同步核对数字**：用脚本比较改前/改后的数字 token 集合，数据性数值必须无增删；个位结构数的差异需人工确认。
7. **分数不能本地承诺**：`aigc_scan.py` 只是特征定位器；实际百分比需重新上传 `main.pdf` 实测，若仍偏高则按新报告继续迭代。

---

## 5. 当前状态、验收与操作约定

- 论文文件：`output/pdf/main.tex`、`output/pdf/main.pdf`（两遍 xelatex、0 warning / 0 overfull）；
- 最终审稿快照与工作文件保持校验一致；9 个审稿代理在最终快照上全部 `pass`；
- 本地扫描 8 维正常；数字 token 核对 lost 为空，added 仅为拆句/分段引入的个位结构数，已人工确认；
- 已按“他人拿到后部署”的方式验证：
  - 7 个技能均可从对应 GitHub 仓库获取，已与本机 `SKILL.md` 做 SHA256 比对全部一致；`aigc_scan.py` 仅用标准库并可运行；
  - 仅复制 `main.tex` 与 `figures/` 到全新临时目录，两遍 `xelatex` 退出码 0、日志 0 warning / 0 overfull、PDF 正常生成；
- 尚需注意：
  - R0–R8 并行审稿依赖客户端（如 Trae）的子代理能力，无法用单个脚本一键启动；需按阶段 4 的角色表与 Prompt 模板手动/通过代理工具并发派发；
  - 首次部署需联网安装 TeX Live 宏包/字体与 PyMuPDF；
- 新一轮流程：把最新 `output/pdf/main.pdf` 上传检测平台 → 下载报告放入 `output/` → 从阶段 0 重新开始；
- 不修改论文工作目录中的其他实验代码、数据与配置；仅在需要时提交 `output/pdf/main.tex`、`output/pdf/main.pdf` 与本文件。

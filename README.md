# 动态关联记忆系统

**课堂报告取数**　[直接阅读实验总览](output/association-final/report.md)　[下载图表、成绩和审查清单](output/association-final/association-results.zip)　[方法和复算](scripts/association_final/README.md)。下载资料包后解压，打开 `index.html` 即可离线查看。共同使用次数实验和任务接续实验分别计分。旧版失败记录和阶段快照供排错使用。

**从 GitHub 克隆后**　使用 Python 3.13，运行 `python -m pip install -r requirements-dev.txt`、`python -B -m pytest -q tests` 和 `python -B -m scripts.current_results`。测试在没有本地研究分词器时会使用临时的词级分词器。仓库包含研究代码、选定发布材料和汇总校验信息。完整的 `--verify` 及从头重放需要本地的逐次运行归档、数据和模型缓存，部分历史文档中的本机路径只供原工作区使用。

**项目日记导入 1.0.1**　[安装包](output/diary-bridge/agentos_memory-1.0.1-py3-none-any.whl) · [导入指南](scripts/diary_bridge/README.md) · [同源日记回归报告](output/diary-bridge/report.md)。固定格式的中英文项目日记由程序读取明确字段，4B 负责理解偏好和当前请求。新导入器从日记恢复了 12,568 条可见事件，统一读取选对 293/600，原生状态规划答对 561/600。

**修复前的同源日记复跑**　[比较结构化事件与从日记抽取的差异](output/diary-replay/report.md)。此前由 4B 重写完整记录时，96/100 段历史没有成功登记任务，V1 证据组正确 71/600，LightMem 原分段 87/600。下列首轮成绩针对不同的历史表示。

**V1 与 LightMem 同题对照**　[逐题查看 600 道请求的证据和原答](output/v1/comparison.html) · [同预算对照图](output/v1/figures/v1-vs-lightmem.png) · [研究报告](output/v1/report.md)。同一个 4B 读取器在自建项目日记上选择任务、材料或追问，V1 证据组正确 290/600，LightMem 原分段 87/600，保留全部末轮分段 97/600。原生 V1 的状态规划另行计分。

**V1 任务接续**　[体验四个场景](output/v1/agent-memory.html) · [Python 与 JSON 行接入](agentos_memory/README.md) · [独立基准与判分](output/v1/benchmark/README.md) · [实验交接](HANDOFF.md)。在项目根目录运行 `python -m agentos_memory demo --open` 可以输入自定义请求。仅生成建议，不启动实际任务。

**当前研究入口**　[动态关联的验证结果与局限](HANDOFF.md) · [任务接续模型与用法](scripts/session_return/README.md) · [已采纳回复的检索接口](scripts/trace_holdout/README.md) · [跨会话任务日志和示例](data/task_resume/README.md) · [中断后恢复工具评测](scripts/workflow_trial/README.md)。新接口均为显式启用，原有检索配置继续兼容。

**新聊天从[实验交接页](HANDOFF.md)开始。** MemConflict 的 LightMem 120 题已完成，三类准确度宏平均 **46.67%**。查结果用 `python -B -m scripts.current_results`；交接页列出了只读核验、已完成实验、可复用缓存和历史脚本的适用范围。

组名：OS人能飞；成员：冯瑞杰、赖均朗。

本项目已提供本地端到端 demo：从原始对话生成记忆和内容关联，结合语义检索与使用关系，调用本机小模型回答。所有推理都在本机完成，不需要云端 API 密钥或费用。

**复现入口**提供逐题回答、运行协议、实际配置、模型摘要和测试记录。可以直接复算 LoCoMo 三段对话 120 题的同机对比分数，也可以恢复这些对话的原始记忆图。[实验复现材料](benchmarks/reproduction/)

MemConflict 的正式生成与判分入口是 `python -m scripts.memconflict_official`，可运行项目检索和 A-MEM 基线，也可导入已保存的回答。[正式运行与旧答案重评](benchmarks/reproduction/README.md#memconflict-正式运行入口)

此前的 32 题读者对照中，17.32 和 13.34 采用项目词级 F1。LoCoMo 三段对话的 120 题采用 A-MEM 作者的 F1 函数。两组的题集、检索流程及其与论文设置的差异见[评测协议自查](benchmarks/reproduction/README.md#2026-12-11-评测协议自查)。

## 逐轮更新用户记忆

每条用户消息逐轮写入。更正用 `--replaces` 指向先前的一条记录。当前检索即使先匹配到旧说法，也会沿更正关系取回有效版本，并跳过以明确假设语开头的发言。查询旧信息时使用 `--view history`；`--view auto` 可识别「更新前」「最初」等明确的历史问法。用 `--as-of` 可以查看某一轮结束时的记忆。

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m associative_memory.live_memory --db runs/live.sqlite --namespace demo append --turn-id t1 --topic 'A 项目上线' --text 'A 项目周五上线。'
& $projectPython -m associative_memory.live_memory --db runs/live.sqlite --namespace demo suggest --topic 'A 项目上线' --text '更正一下，改到周一上线。'
& $projectPython -m associative_memory.live_memory --db runs/live.sqlite --namespace demo append --turn-id t2 --replaces t1 --text '更正一下，改到周一上线。'
& $projectPython -m associative_memory.live_memory --db runs/live.sqlite --namespace demo recall --text 'A 项目哪天上线？'
& $projectPython -m associative_memory.live_memory --db runs/live.sqlite --namespace demo recall --view history --text 'A 项目原来哪天上线？'
```

`suggest` 只提供候选更正目标。确认后用 `append --replaces` 写入。`recall` 输出原文和来源，`ask` 通过本机 Ollama 生成回答。逐轮实验按提问时已经发生的交互固定证据，另有 LoCoMo 时间切片和两条证据上限的压力测试。

命令行的 `recall` 和 `ask` 默认按词面相似度检索。`--view auto` 用正则判断问题是否在问旧值，再用词面相似度尝试定位对应的更正。这是实验中的规则基线，换一种问法可能改变路由结果。

`--view versions` 按同一条已确认的更正链取证。命中任一版本时，先选当前可见的最新版本，再带上较早版本。版本顺序使用消息序号 `seq`，`--as-of` 可以限定查看到第几条消息。

`receive` 保存收到的原话，并用本机模型寻找可能有关的旧消息。模型能从两句原话中各摘出证据时，系统记下这条可能的更正关系。查到其中一句时，可以在证据预算内一起带出另一句。确认过的更正用 `append --replaces` 提交。

```powershell
& $projectPython -m associative_memory.live_memory --db runs/live.sqlite --namespace demo receive --turn-id t3 --text 'A 项目现在改在周二上线。'
```

要从一条消息中分别记住多项事实，可以用 `receive --facts`。原话和能从原话中逐字核对的事实一起保存。`ask --view atom` 用语义检索找原话或事实片段。`linked_atom` 还会带出同一属性的前后版本。`fusion` 合并原话和事实的排序，再读取完整原话。这些视图都支持 `--as-of`。

```powershell
& $projectPython -m associative_memory.live_memory --db runs/fact-demo.sqlite --namespace demo receive --facts --turn-id t1 --text '我住在里斯本，平时坐电车通勤。'
& $projectPython -m associative_memory.live_memory --db runs/fact-demo.sqlite --namespace demo ask --view atom --text '我平时怎么通勤？'
```

`scripts/cupmem_state_smoke.py` 可用固定的更正决定测试 CUPMem 作者的状态存储，检查改后值、旧档案和无关事实。脚本使用独立的上游检出目录，运行时不调用模型。 [CUPMem 原始实现](https://github.com/icedreamc/STALE/tree/ea7d391103a151927cd29d2f01d87597a782bdcb/cup_mem)

一条消息含多个事实时，可按原文中的唯一片段局部更正。例如将 `t1` 中的 `周五` 更新为 `周一`，同一条里的负责人等其他信息会保留。

```powershell
& $projectPython -m associative_memory.live_memory --db runs/partial-demo.sqlite --namespace demo append --turn-id t1 --text 'A 项目周五上线，负责人是林同学。'
& $projectPython -m associative_memory.live_memory --db runs/partial-demo.sqlite --namespace demo append --turn-id t2 --replaces t1 --old-text '周五' --text '周一'
```

尚未确认新值时，可以先给原文中的唯一片段打待核实标记。当前检索会显示标记并保留其他事实，历史视图仍可查原文。用同一个目标和片段写入 `--state confirmed` 可以解除标记。

```powershell
& $projectPython -m associative_memory.live_memory --db runs/partial-demo.sqlite --namespace demo mark --turn-id check1 --target t2 --quote '周一'
```

已知要追溯哪次更正时，可用 `--before-update` 直接查询该次更正前的有效版本。下面的查询会返回 `t2` 写入更正之前的上线时间。

```powershell
& $projectPython -m associative_memory.live_memory --db runs/partial-demo.sqlite --namespace demo recall --before-update t2 --text 'A 项目更正前是哪天上线？'
```

### 复用 CUPMem 处理状态更正

`associative_memory.cupmem_adapter` 把本项目的对话库接到 CUPMem 原版。CUPMem 负责抽取状态、判断更正、保存旧状态和回答问题。本项目负责读入已保存的对话，并接入同一套本地问答模型和向量检索。适用于居住地、通勤方式等 CUPMem 支持的状态。每次运行按已有消息顺序重建状态，可用 `--as-of` 限定消息范围。直接运行会返回状态，也可传入一条或多条 `--question` 让 CUPMem 回答。 [上游代码及许可证](https://github.com/icedreamc/STALE/tree/ea7d391103a151927cd29d2f01d87597a782bdcb)

默认复用同一项状态的更正和存档。`--full-pipeline` 会启用 CUPMem 原版的跨状态失效推断，包括猜测搬家是否影响其他习惯。

```powershell
$cupCheckout = '.local/baselines/cupmem-stale'
git clone --filter=blob:none --sparse https://github.com/icedreamc/STALE.git $cupCheckout
git -C $cupCheckout checkout --detach ea7d391103a151927cd29d2f01d87597a782bdcb
git -C $cupCheckout sparse-checkout set cup_mem
& $projectPython -m pip install --target .local/baselines/cupmem-deps 'openai>=1.0' 'httpx>=0.24'
& $projectPython -m associative_memory.live_memory --db runs/cupmem-demo.sqlite --namespace demo append --turn-id home1 --text 'I live in Porto as my primary residence.'
& $projectPython -m associative_memory.live_memory --db runs/cupmem-demo.sqlite --namespace demo append --turn-id home2 --text 'I moved from Porto to Lisbon. Lisbon is my primary residence now.'
& $projectPython -m associative_memory.cupmem_adapter --db runs/cupmem-demo.sqlite --namespace demo --question 'Which city do I live in now?'
```

远端局部更正实验的独立答题请求可以用 `--batch-size 8` 批量生成，默认逐条运行。复用已经固定的证据时，可在评分阶段传入 `--reuse-retrieval`，模型权重、证据预算和案例仍按原协议核对。

## 组员快速上手

在仓库根目录使用 PowerShell 和 Python 3.13。基础演示和单元测试可以直接用仓库里的中文样例运行。

```powershell
py -3.13 -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
& $projectPython -m pip install -r requirements.txt
& $projectPython -m unittest discover -s tests
& $projectPython -m associative_memory demo --output runs/team-demo
```

要运行带模型回答的完整演示，先安装并启动本地 Ollama，再在同一个 PowerShell 窗口执行下面的命令。运行结果见 `runs/team-full-demo/report.html`。每次运行用一个新的输出目录。

```powershell
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
New-Item -ItemType Directory -Force -Path '.local/tokenizer' | Out-Null
Invoke-WebRequest -Uri 'https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer.json' -OutFile '.local/tokenizer/tokenizer.json'
Get-FileHash -Algorithm SHA256 '.local/tokenizer/tokenizer.json'
& $projectPython -m associative_memory.full_demo --profile compact --budget 2000 --output runs/team-full-demo
```

分词器的 SHA-256 应为 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`。

## 协作与当前结果

- 从 `main` 开工作分支，完成后提交合并请求。实验改动附上样本编号、模型、评分设置和结果摘要，方便另一位组员复核。
- 本机缓存和新的运行输出放在 `.local/` 或 `runs/`。已完成实验的逐题结果和运行设置见[实验复现材料](benchmarks/reproduction/)。
- 已完成三段对话共 120 题的同机对比。我们冻结检索后的得分为 41.60，A-MEM 作者实现为 24.49。两边共用作者回答提示和向量模型时，我们的记忆得 34.80。题型分数和拒答统计见[三段对话汇总](benchmarks/locomo/three_dialogues.json)。
- LightMem 已在固定的 MemConflict 120 题上完成扩测。项目方法与 A-MEM 在该题单上的同配置结果仍待测；历史提议中的 HeLa-Mem 尚未列入已验证结果。[最新状态](HANDOFF.md)

使用 LoCoMo 时，从官方仓库下载固定版本的数据，再按需生成本地子集。

```powershell
New-Item -ItemType Directory -Force -Path 'data/locomo' | Out-Null
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json' -OutFile 'data/locomo/locomo10.json'
& $projectPython scripts/prepare_locomo.py --sample conv-26
& $projectPython scripts/prepare_locomo.py --sample conv-30
```

## 一键运行与查看

本地文件包括两页项目实验结果 `output/final/动态关联记忆系统实验结果.pdf`、中文情景逐题报告 `runs/usage_final/paired/report.html` 和公开问答逐题报告 `runs/official_pilot_40/report.html`。以下记录保留各阶段使用的评测口径。

在同机单段公开对话的 32 道可回答新题上，本系统得分 33.76，A-MEM 作者实现得分 15.00。自建中文测试集另测历史共同检索的作用。36 道测试题按三种历史顺序运行，自动建图下静态和动态的平均证据召回率均为 72.69%，证据齐全率均为 38.89%。主题延续时动态召回高 5.56 个百分点，切换主题或遇到相似实体干扰时各低 2.78 个百分点。

### 复跑历史使用实验

24 个自建情景分为 6 个开发情景与 18 个测试情景。事实、早期请求、人工内容关系和后续问题的评分标注分别保存在 `data/usage_study/`。下面的命令使用本地模型和缓存，在新的目录里生成结果。建库与配对评测各自需要一个尚未使用的输出目录。

```powershell
.\scripts\start_local_model.ps1
$env:PYTHONUTF8='1'
$projectPython='C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe'
& $projectPython -m associative_memory.usage_data prepare
& $projectPython -m associative_memory.usage_data build --output runs/usage_rerun
& $projectPython -m associative_memory.usage_study --build runs/usage_rerun --output runs/usage_rerun/paired
& $projectPython -m associative_memory.usage_report --build runs/usage_rerun --output runs/usage_rerun/paired
```

### 同机 A-MEM 正面对照

本轮以双方实际运行的结果计算差值。试验使用 RTX 5060 Laptop、本地 Qwen3.5 4B 和同一份 conv-26 完整历史。抽样种子、问题编号、比较指标与代码指纹已写入 `runs/official_pilot_40/protocol.json`。共 40 道问题，五类各 8 道，均未出现在此前该对话的 30 题评测中。

本轮 40 题的逐题报告 `runs/official_pilot_40/report.html` 包含正常回答、拒答、分题型结果和共同读者对照。以下为首次固定配置的分数，按作者的词集合 F1 计分，满分 100。

| 方法 | 可回答题 F1（32题） | 全部 F1（40题，修正对抗题参考答案） | 正确拒绝诱饵 | 平均检索上下文 tokens |
|---|---:|---:|---:|---:|
| A-MEM 作者实现 | 15.00 | 15.50 | 1/8 | 5233 |
| 我们的系统 | **33.76** | **30.51** | 1/8 | 1987 |
| 我们的记忆配 MiniLM 和作者回答提示 | 33.63 | 31.91 | 2/8 | 2443 |

主要对照的差值为 **+18.76 个 F1 点**。32 道可回答题中有 13 题提升，5 题退化，14 题持平。按题型在该对话内重采样的 95% 区间为 +6.36 至 +31.40 个点。开放域题上我们的 7.29 低于 A-MEM 的 13.04。模型在可回答题上拒答 5 次，A-MEM 拒答 2 次。两边的对抗题都出现 7 次误选，回答时混淆人物经历是一个明显问题。这是本机单模型、单对话的试验，新问题共用既有历史，尚待跨其他对话复核。

作者建库完成 419 条 note、838 次有缓存凭据的模型请求，上游错误计数为空。补充的时间处理候选将预先固定的新题可回答 F1 从 33.76 提至 41.64，但在之前的开发题上从 54.48 降至 54.30，因此按试验前标准保留为实验选项。主报告保留上表原结果。

另用 16 道未用题做人物归属核查，正反候选各 8 道，模型只看到问题、一个候选和检索原文。初次选择答对 14/16，额外证据核查后为 13/16，诱饵拒绝仍为 6/8，故该核查暂不进入默认链路。唯一改变决定的题 q0094 问 Melanie 的彩绘碗，引用的 D4:5 却是 Caroline 表示“我的彩绘碗”。按原始标注保留扣分，逐题证据在 `runs/attribution_mix_16/`。这个候选验证实验使用另选样本与通用选择提示，成绩不能与上表的作者对抗题直接互换。

- A-MEM 采用作者仓库固定提交的记忆核心和 `advancedMemAgent` 的建库、关键词生成、分类提示及问答方法。作者请求经本地缓存传输到 Ollama，保留请求的采样温度、MiniLM 向量模型和完整的 top-10 关联检索文本。
- 项目版本采用已冻结的紧凑检索实现、本地 Qwen 向量模型和 2000-token 记忆上限。普通问题使用项目回答提示。对抗题两边使用相同的两个选项和选项顺序。
- 另设共用读者组。它用作者生成的同一关键词、MiniLM、相同回答提示和采样参数检索我们的记忆。该组每题可用的证据预算上限取自当题 A-MEM 的实际上下文长度。两边建库算法及构建时的元数据不同。

主要指标取 32 道可回答题的作者口径 F1。8 道对抗题另报诱饵拒绝正确数，并同时保留作者更正前后的评分方式。对照来自同一段历史，此前已有题目参与开发，新题结果的解释范围限于本次试验。复跑命令如下，需先启动本机 Ollama。已有同名目录仅用于同一固定协议的续跑。

```powershell
$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1'
& '.\.local\amem_env\Scripts\python.exe' -m associative_memory.official_pilot --output runs\official_pilot_40
& 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe' -m associative_memory.official_pilot_report runs\official_pilot_40
```

### 运行课程 demo

```powershell
Set-Location D:\agentos
.\run_full_demo.ps1
```

每次在 `runs/full-时间/` 建立新结果目录。打开其中的 **report.html**，可以查看对照表，逐题展开答案、来源、最终上下文和检索路径。模型输出按文本转义显示，不执行其中的脚本。

默认脚本使用紧凑证据模式，记忆预算为 2000 tokens。已生成的中文演示位于 `runs/compact_demo_v2/report.html`。复跑上一版可用 `.\run_full_demo.ps1 -Profile legacy -Budget 512`，该版本的原始报告在 `runs/demo_release/`。

**公开对照总报告：`runs/public_comparison/report.html`。** 其中同时保留 512-token 主对照、2000-token 探索性预算对照、充分填充原始/结构化向量控制组，以及逐题答案与证据。

若只想运行不使用语言模型的早期机制测试：

```powershell
.\run_demo.ps1
```

该早期版本使用词项 TF-IDF 与 UTF-8 字节预算，不能与完整模型版本的分数混为一谈。

## 对记忆库提问

```powershell
& 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe' -m associative_memory.ask --db runs\compact_demo_v2\memory.sqlite --namespace projects --mode static --text '需要在周五上线的项目由谁负责？'
```

支持 `raw`、`vector`、`static`、`dynamic` 四种模式。输出包含真实模型回答、模型建议的引用、完整上下文及来源。引用编号存在不代表它必然足以支持答案，仍可在报告中检查原文。查询读取冻结状态，不更新使用关系。

## 11月19日的记忆与回答优化

新版将内容元数据用于索引。回答时按对话顺序提供带来源编号、说话人和时间的原文，每条来源只占用一次预算。检索同时考虑原文向量、结构化记忆向量和词项匹配。内容边的加分取决于邻居本身与问题的相关度，种子的相邻发言仅取自同一会话。对于 yesterday 等明确的相对时间，系统从发言日期换算，并保留原话供核对。

同一预算上限下，开发对话 conv-30 的旧版实际使用约 1829 tokens，新版约 1989。评测中的四组分别使用旧版、仅新检索、仅新回答指令，以及两者合用。新指令要求回答足够简短，必要时可依据有日期的证据作近似推断，证据缺失时继续拒答。无答案探针单列，拒答审计保留每题原始回答与引用，核对相同读者使用的上下文哈希和本机模型响应缓存。

11月19日的逐题对照报告 `runs/memory_optimization_report/report.html` 包含以下结果。每个单元格为相同 30 道问题的 LoCoMo 官方问答 F1，满分 100。conv-30 用于开发，conv-26 为另外一段对话，算法、参数及样本清单在复核评分前固定。

| 对话 | 旧版 | 只改回答 | 只改记忆 | 两者合用 | 有参考答案题上的拒答 |
|---|---:|---:|---:|---:|---:|
| conv-30 | 35.06 | 41.50 | 47.51 | **57.36** | 8 → 1 |
| conv-26 | 18.12 | 30.52 | 43.09 | **50.39** | 9 → 1 |

在预留对话上，标注证据召回从 59.2% 升至 86.8%（29 题有证据标注），平均实际上下文从 1895 升至 1986 tokens。新版有 19 题 F1 提高、4 题下降、7 题持平。结果适用于这两段冻结对话的静态检索与回答，使用边的在线学习效果仍要单独验证。

**拒答核查。** 开发对话尚有 1 道舞蹈课日期题漏掉标注证据；预留对话尚有 1 道海滩次数题找齐两条标注记录后仍拒答。6 个无答案探针分别在两段历史上运行，旧版和新版均为 12/12 正确拒答。60 道正式题中，15 题从拒答变成回答，其中 7 题 F1 满分、7 题部分得分、1 题零分。另有明显的错误回答，例如旧开发对话中将开店原因误解成推广店铺的目的。预留对话中，`last year` 与参考答案 `2022` 的 F1 为零，说明词项分数还受答案形式影响。报告保留完整的原文引用便于核查。

复跑已有记忆快照上的新版对照示例（输出目录须为新路径）：

```powershell
& 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe' -m associative_memory.optimize_eval --namespace conv-30 --db runs\locomo30_full_2000\memory.sqlite --labels data\locomo\conv-30\evaluation.json --output runs\my_opt_comparison
& '.\.local\amem_env\Scripts\python.exe' scripts\score_locomo.py --run runs\my_opt_comparison --labels data\locomo\conv-30\evaluation.json
```

## 当前实现

- SQLite 保存原始记录、记忆、内容边、使用边及事件；对话命名空间和实验运行相互隔离。
- 本地 Qwen3.5 4B 生成检索元数据并判断内容关联；原文保留在 note 中，防止提取模型漏掉唯一证据。
- Qwen3 Embedding 0.6B 在 CPU 上生成语义向量，按模型 digest 与完整输入缓存。
- 固定种子的一跳扩展、按邻居去重的最大关联传播、真实 tokenizer 下的上下文预算。
- 支持阶段根据预算裁剪后的共同选择更新使用边；有界强化、惰性衰减、幂等事务。
- 测试阶段不学习，保存零历史一致性与冻结状态检查；学习前后快照和输入/配置/代码哈希可追溯。
- 生成结果缓存包含模型 digest、问题、上下文、Schema、采样及窗口参数。输入输出超过窗口时报错，不静默截断。

尚未完成完整事实版本管理、长期巩固或大规模测试。当前使用反馈是**模拟共同检索**，不能等同于回答中的真实贡献。

### 开发样例上的变化

当前 3 个自建开发情景、30 条原始记录，共 6 道问题。所有方法共享生成模型、语义向量和 **512 tokens** 的记忆预算。

| 方法 | 严格答案精确匹配 | 字符 F1 |
|---|---:|---:|
| 原始向量 | 4/6 | 0.789 |
| 结构化向量 | 4/6 | 0.789 |
| 静态关联图 | 5/6 | 0.956 |
| 动态关联图 | 5/6 | 0.956 |

精确匹配是字符串指标，不是人工正确率；正确答案中的附加文字也可能使其失分。静态图在一题上改变排序并改善回答，动态强化目前没有额外收益。样例少且用于开发，不能据此宣称泛化提升或统计显著性。

`runs/full_local_v1/` 保存直接提取事实的失败方案：30 条原文只形成 19 条记忆，部分事实丢失，结构化版本仅 3/6 精确匹配。后续改成保留原文、生成辅助元数据，结果位于 `runs/full_local_retained/`、`runs/full_local_verified/` 和最新的 `runs/demo_release/`。这种形成策略的改善不能全部归功于图或动态更新。

## 原论文方法与公开对照

### A-MEM 基线定位更正

之前表中的11.51/16.76是**受限核心诊断**：虽然使用了原作者的记忆构建代码，但我省略了原评测器的查询关键词扩展和日期类提示，并额外施加512/2000-token裁剪。不能把这列当作标准A-MEM基线，也不能用它证明本系统超过A-MEM。原数字保留供诊断，报告已将这一限制移到显著位置。

已利用原缓存恢复记忆状态，并执行原作者 `advancedMemAgent` 的查询扩展和 `answer_question` 方法。相同30题上，本地补测F1为 **35.33**，明确拒答2题；旧2000-token版本F1为16.76、拒答17题。旧17题中13题没有召回标注证据，4题已含标注证据却仍拒答，包括日期近似推断和直接理由提取。

补测使用16k生成窗口，保留完整检索结果，平均约4363 tokens；采用作者回答温度0.7、题型提示，仍使用本地Qwen3.5 4B量化模型和原先greedy构建的记忆。因此这不是论文原数字复现，也不能与2000-token统一对照直接横排。拒答减少不等于全对：补测仍有日期错误。

补测结果：`runs/amem_native_evaluator_local/report.html`；拒答审计：`runs/public_comparison/unknown_audit.json`。没有为减少Unknown而修改参考答案或只重跑成功题，30题全部保留；未将参考答案传入原作者方法的 `answer` 参数，类别5不在这批预选题内。

按要求已运行 A-MEM 原作者核心代码。固定 commit 为 `f9a173dec325d84fcc97e7828775c7b241c33466`，上游 `memory_layer.py` 未改写；本机适配器只替换模型调用和设备配置，并显式统一回答预算。依赖隔离在 `.local/amem_env/`，使用作者原来的 MiniLM 向量模型。

`runs/amem_original_core_local/` 是自建情景上的适配试运行。模型、提示词和上下文预算与论文不同，且不包含原评测器全部预处理，因此**不是论文数值复现**；它的 embedding 也与本系统不同，不能作严格的单模块消融。

公开实验已预先固定 LoCoMo `conv-30` 的完整 369 条记录和 30 道分层抽样问题。题目清单、随机种子、数据哈希在 `data/locomo/conv-30/manifest.json`。记忆构建不接收问题标签。

本次已完成原作者核心代码和本系统四组对照。原始输出目录为 `runs/locomo30_amem_original/` 与 `runs/locomo30_full_local/`；统一读者后的正式评分目录见下表。全部30道预选题均保留，无漏题、重复题或超预算上下文。

| 方法 | 512 tokens 官方 F1 | 2000 tokens 官方 F1 |
|---|---:|---:|
| 原始向量 候选10条 | 17.74 | 21.99 |
| 原始向量 充分填充预算 | 未测 | 28.23 |
| 结构化向量 候选10条 | 16.09 | 34.20 |
| 结构化向量 充分填充预算 | 未测 | 30.77 |
| 静态关联图 | 12.41 | 35.06 |
| 动态关联图 无支持历史 | 12.41 | 35.06 |
| A-MEM 原作者核心适配 仅供参考 | 11.51 | 16.76 |

F1 采用 0 至 100 的展示尺度，不能称为准确率。2000-token 下，静态图比充分填充的原始向量高 **6.83 个点**；但比结构化向量仅高 **0.87 个点**，且有4题改善、8题退化。主要收益不能全部归于图。512-token 下图扩展反而退化。公开组没有支持历史，动态与静态相同是预期行为，尚无动态强化独立收益证据。

2000-token 是在512-token诊断后增加的探索性预算分析，不是新的独立测试。选择2000是恢复设计书原定预算，并且各方法、全部问题一致使用。两个充分填充控制组排除了只因原始基线候选不足而产生的虚假优势；不根据得分挑选或删除结果。

缓存审计完整重放了作者代码的记忆状态和30题检索上下文，没有新增模型推理：原始候选证据召回37.78%，关联扩展后48.89%，裁剪至512 tokens后20.00%；扩展上下文平均4213 tokens。原代码适配低分确实受到预算裁剪影响，不能据此判定原论文无效。完整审计在 `runs/locomo30_amem_audit_verified/`。

公开答案生成前已固定英文回答协议 `data/locomo/conv-30/answer_protocol.json`。所有方法的全部冻结上下文已统一重新回答，不按结果筛题；原始输出保留。作者输出中的来源编号按完整时间戳和原文前缀校验，修复了一题中短句子串误认来源的问题。2000-token 协议在 `answer_protocol_2000.json` 中单列为探索性诊断。

```powershell
# 仅在上游运行完成后执行；输出目录必须不存在
& 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe' -m associative_memory.fixed_reader --run runs\locomo30_amem_original --output runs\locomo30_amem_reader_en
& 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe' -m associative_memory.fixed_reader --run runs\locomo30_full_local --output runs\locomo30_local_reader_en

# 使用官方 LoCoMo F1 函数；拒绝未完成、漏题、重复题或超预算的结果
& '.\.local\amem_env\Scripts\python.exe' scripts\score_locomo.py --run runs\locomo30_amem_reader_en
& '.\.local\amem_env\Scripts\python.exe' scripts\score_locomo.py --run runs\locomo30_local_reader_en
```

只有单个对话，不能将 30 道问题当作 30 个独立用户样本。这里使用官方 F1 而非开发集字符 F1。没有历史使用问题的公开冻结协议中，动态图退化为静态图，这不能证明动态学习收益。

2000-token 结果分别位于 `runs/locomo30_local_reader_2000/`、`runs/locomo30_amem_2000/`；两个预算填充控制在 `runs/locomo30_raw_fill_2000/` 与 `runs/locomo30_vector_fill_2000/`。`python -m associative_memory.compare_public` 会重新校验六组结果目录：核对标签哈希、全部问题、实际token数，并将360条方法回答逐一与原始模型响应缓存比对，再生成总报告。

## 本机运行环境

已配置 Windows Python 3.13、NumPy 2.3.3、tokenizers 0.22.2。脚本使用当前电脑的绝对解释器路径，换机需调整并安装 `requirements.txt`。

- 生成模型：`qwen3.5:4b`，Q4_K_M，本地文件约 3.32GB。
- 向量模型：`qwen3-embedding:0.6b`，本地文件约 639MB。
- 运行器：Ollama 0.40.16 独立版，目录 `.local/ollama-v0.40.16/`。
- 模型目录：`.local/models/`；缓存：`.local/model_cache/`；tokenizer：`.local/tokenizer/tokenizer.json`。
- 服务仅监听 `127.0.0.1:11434`，禁用 Ollama 云功能，客户端不使用远程地址或云回退。

```powershell
.\scripts\start_local_model.ps1
# 单独的功能探针，不是正式评测
& 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe' -m associative_memory.local_smoke
# 立即释放模型显存
& '.\.local\ollama-v0.40.16\ollama.exe' stop qwen3.5:4b
```

模型空闲 5 分钟自动卸载。已实测 4096 上下文完全在 GPU 运行；8192 上下文也已用于作者代码适配。生成阶段的速度、显存和首次初始化耗时会随负载变化，不把短探针速度当作长文吞吐保证。

模型已下载好，通常无需再次联网。此电脑代理使用 Fake-IP DNS，首次下载通过现有代理 `127.0.0.1:7890` 完成，启动参数为 `-HttpsProxy http://127.0.0.1:7890`；换机不能照搬该地址。没有修改全局代理、系统 PATH 或开机启动。

## 测试与结果文件

```powershell
& 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe' -m unittest discover -s tests -v
```

测试覆盖来源与命名空间、严格一跳、预算边界、幂等和回滚、并发快照、冻结状态、缓存、tokenizer 固定、模型提取的原文回填，以及评分完整性。

| 产物 | 用途 |
|---|---|
| `report.html` | 可展开的逐题报告，无外部网络资源 |
| `results.jsonl` | 全部答案、上下文、分数、来源、路径 |
| `summary.json` | 本轮指标；公开最终分数以 `official_scores.json` 为准 |
| `manifest.json` | 运行完成标记、模型/代码/数据哈希、配置及限制 |
| `checks.json` | 零历史和冻结状态检查 |
| `model_calls.json` | 各阶段真实调用与缓存命中、token 数与耗时 |
| `built.sqlite` / `learned.sqlite` | 构建后及支持阶段后的快照 |
| `memory.sqlite` | 记忆与完整事件记录 |

复用构建快照必须通过来源校验，不接受已经学习或测试的数据库作为初始状态。中断产生的不完整输出不会被评分器当作完成结果。

参考：[A-MEM 作者实现](https://github.com/WujiangXu/A-mem)、[LoCoMo 官方数据](https://github.com/snap-research/locomo)、[本地模型说明](https://ollama.com/library/qwen3.5:4b)。

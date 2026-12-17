# 实验复现

**12 月 17 日复核**　课堂取数见[实验总览](../../output/association-final/index.html)和[审查清单](../../output/association-final/catalog.csv)。下面是早期复现说明，保留原有评分口径。早期 120 题含对抗题，不能把该分数与后续 96 题的语义正确率或 LoCoMo F1 拼成同一张比较表。

交接时先看[当前实验交接页](../../HANDOFF.md)；现有成绩的只读入口为 `python -B -m scripts.current_results --verify`。下面的 LoCoMo 120 题与 MemConflict 120 题是两个独立实验。

主实验是固定的三段 LoCoMo 对话，共 120 道题，每道题有三个方法的回答。这里公开回答、分数、证据编号、上下文用量、回答请求摘要和可恢复的记忆图。

| 方法 | 全部题目得分 | 可回答题得分 | 正确拒答 |
| --- | ---: | ---: | ---: |
| A-MEM 作者实现 | 24.49 | 19.79 | 10/24 |
| 本项目的冻结检索 | 41.60 | 42.21 | 9/24 |
| 本项目的记忆配作者回答提示和 MiniLM | 34.80 | 31.00 | 12/24 |

[汇总与固定协议](../locomo/) · [模型和软件版本](environment.json) · [测试记录](test_results.txt) · [文件校验清单](manifest.json)

## 2026-12-11 评测协议自查

### MemConflict 正式运行入口

在仓库根目录运行 `python -m scripts.memconflict_official`。入口按 SHA-256 验证官方数据、生成驱动、模型客户端和评分代码。生成和评分使用独立输出目录，每次新运行记录协议与状态。以下是明确需要新实验时使用的 PowerShell 示例；省略 `--cohort` 将覆盖整个公开扩展集。

```powershell
python -m scripts.memconflict_official fetch
# 配置官方 OpenAI 兼容后端的 OPENAI_API_KEY、OPENAI_MODEL，可选 OPENAI_BASE_URL。
# 温度、最大输出及 A-MEM 建库模型同样读取官方环境变量。
$cohort = 'benchmarks/reproduction/experiments/memconflict-eight-history-120.json'
python -m scripts.memconflict_official generate --system amem --cohort $cohort --out runs/new-amem-120
python -m scripts.memconflict_official generate --system predecessor --cohort $cohort --out runs/new-predecessor-120
python -m scripts.memconflict_official score --predictions runs/new-predecessor-120/predictions.jsonl --out runs/new-predecessor-120-judged
python -m scripts.memconflict_official score --predictions runs/new-amem-120/predictions.jsonl --out runs/new-amem-120-judged
```

两种系统共用官方的会话顺序、写入粒度、原问题、回答提示和检索深度。A-MEM 调用上游库的创建入口；`predecessor` 接入项目的“语义检索＋较早会话记录”策略，按最终相关度顺序交付记忆。该策略用于先前的读者实验，动态边权的交互实验另见项目历史使用实验。生成默认覆盖锁定的公开扩展版，三个题型全部包含。如需复跑登记的 32 题，可为**两边**加 `--cohort runs/scnet-live-amem-nonchange/protocol.json`。子集按用户下标、会话号、题号联合选择，并保留提问前的会话。论文原始 12 名用户与公开版的映射仍待核实。

依赖包括项目基础依赖、`python-dotenv`、`openai`、`tenacity`；原生 A-MEM 另需作者的 `agentic_memory` 库。项目检索默认使用 `sentence-transformers` 加载固定版本的 Qwen3-Embedding-0.6B，也支持用 `--encoder` 指定已有 DCU 编码器脚本。生成和模型裁判会调用所配置的服务。[官方评测驱动](https://github.com/TaoZhen1110/MemConflict/blob/ec51d5d36e87f7665d1337f3a88cbde95fc2a964/Evaluation/eval_a_mem.py) · [官方环境示例](https://github.com/TaoZhen1110/MemConflict/blob/ec51d5d36e87f7665d1337f3a88cbde95fc2a964/.env.example)

已有结果可直接导出、重评。下例使用 27B 已保存的答案，改为 `--answer reference_4b` 可取出逐题配对的 4B 答案。

```powershell
python -m scripts.memconflict_official export-archive --archive runs/scnet-live-our-32-qwen38-27b/results.json --answer current --out runs/review-27b-input
python -m scripts.memconflict_official score --predictions runs/review-27b-input/predictions.jsonl --out runs/review-27b-judge
```

默认评分调用上游模型裁判并保留其理由和判分方法；`--rules-only` 显式使用上游离线回退规则。`summary.json` 按题型报告 AA、各判分方法题数及人工复核状态。仅当三类题均有覆盖时才给三类宏平均。新生成的结果保留排名并计算各 K 的官方白盒指标；旧答案归档缺少可信的原始排名，仅输出答案指标。模型裁判回退数与人工复核状态应随正式分数一起公布。历史读者回放脚本中的项目词级 F1 已改为显式选项 `--diagnostic-word-f1`。

### LightMem 在 120 道 MemConflict 题上的本组实测

8 位用户，每位用户每类 5 题。LightMem 使用 Qwen3.5-4B 作答，DeepSeek V4.1 Flash 按固定版本的 MemConflict 规则判分，三类各 40 题。指标以百分比列出。

| 系统与样本 | 动态答案准确度 | 更新顺序一致性 | 静态答案准确度 | 冲突识别 | 条件答案准确度 | 三类准确度宏平均 |
|---|---:|---:|---:|---:|---:|---:|
| LightMem，本组 120 题 | 40.00 | 47.50 | 32.50 | 40.00 | 67.50 | **46.67** |

缓存包含 996 份写入回执和 22,949 条事实。按会话回放缓存的向量后，原 32 题的前五条记忆内容、顺序及编号全部与原记录吻合，复用这些题的回答和判分。新增 88 题中，动态 40 题、静态和条件各 24 题，对应答案准确度为 40.00%、35.42%、66.67%。全部 120 份裁判结果已按逐题回执核验，人工复核待完成。本行使用扩展版数据中的这 8 位用户，论文原表另有自己的用户与模型配置。[冻结题单](experiments/memconflict-eight-history-120.json) · [成绩、费用与校验记录](experiments/memconflict-lightmem-4b-120-deepseek.json)

### 与论文结果的可比范围

接入验证使用已保存的 4B／600、4B／1,400 和 27B／600 三组回答。96 份答案分别经过新入口和固定版本的上游整用户评分函数，两边的离线规则分支在每道题的黑盒指标上完全相同。生成链路另用两会话测试数据核查了时间边界、前三条回答上下文和前五条检索记录。正式模型裁判及人工复核尚待运行。[接入验证记录与逐题文件校验值](experiments/memconflict-official-integration.json)

**MemConflict 的 17.32 和 13.34 只表示同一组 32 题、相同检索证据下，4B 和 27B 的项目词级 F1。** 论文表 3 报告三种冲突类型的答案准确度，再取宏平均。作者用模型按语义判题并由人复核。我们另做的“正确／错误／歧义”盲评也使用项目口径。此前把本地 A-MEM 对照笼统称为“官方复现”超出了实测范围。[论文第 3、4 节](https://arxiv.org/html/2605.20926v1) · [固定版本的官方评分代码](https://github.com/TaoZhen1110/MemConflict/blob/ec51d5d36e87f7665d1337f3a88cbde95fc2a964/Evaluation/eval_scoring.py) · [核查数据、来源和校验值](experiments/protocol-audit-20261211.json)

| 环节 | 官方依据 | 本地实际运行及影响 |
|---|---|---|
| 数据和抽样 | 论文实验有 12 个虚拟用户。仓库初版文件为 6 人、746 个题目条目，扩展文件为 30 人、3,750 个条目。 | 本地数据与固定提交的扩展文件逐字节一致。32 题来自 8 人，静态和条件冲突各 16 题，动态冲突 0 题。只有 4 题来自初版已有的用户。论文 12 人的精确名单尚待核实。项目还排除了历史题及重复文本。这个样本算不出论文的三类宏平均。 |
| A-MEM 写入和检索 | MemConflict 的驱动调用 `agentic_memory` 库，默认每条用户发言建一条记忆，用原问题调用 `search_agentic`，给读者前 3 项，并检索至少 5 项供诊断。 | 远端 4B 接的是 A-MEM 的 LoCoMo 评测代码，将 18,040 条用户发言合成 2,545 个块，再生成检索关键词，取 top-10 及关联文本后按预算裁剪。两种写法产生不同的笔记、邻居和更新机会。 |
| 模型、提示和预算 | 论文说明使用 `gpt-5.0-mini`；发布脚本的 A-MEM 建库模型缺省为 `gpt-4o-mini`，回答模型可配置。官方 A-MEM 回答提示要求先指出矛盾，再给最有证据的结论。 | 本地使用 Qwen、贪心解码、关闭思考。32 题的提示要求倒查先前值，证据不足答 Unknown，答案尽量短。项目设定总输入 600、输出 64 token。同一 4B、同一提示和检索策略下，把输入改为 1,400，词级 F1 从 17.32 变为 25.28。27B 最长实际输出 11 token，这轮答案均在 64 上限内结束。 |
| 项目侧实际运行的检索 | 论文白盒结果按相关度排名，主要报告前 3 项的支持证据命中与名次。 | 本地先检索原文，再尝试加入一条较早会话的相关记录，最终按时间排序，每题送入 7～13 条原文。与相同提示和预算下的历史检索相比，补早期记录在 32 题里改变了 12 题的输入和 4 题的 4B 回答。此路径没有跨查询更新边权；送给读者的时间顺序也不能用作官方相关度排名。 |
| A-MEM 输出和失败 | MemConflict 的库入口、A-MEM 作者原版 JSON 入口和作者稳健版是不同的实验条件。 | 384 token 写入上限及截断重试由本地适配设定。4B 中止时，248 条已返回的演化回复有 214 条格式无效，产出问答 0 条。27B 稳健版只在冻结邻居上跑了两条写入，另有一次强制重写诊断。这些结果验证了写入分支。 |
| LightMem | MemConflict 论文的六个基线中没有 LightMem。LightMem 自己的 LoCoMo 示例另有建库、离线更新、检索及判分入口。 | 移植版设定写入上限 512 token、按会话强制切分，并修复截断列表。996 条回复里有 786 条原始 JSON 解析失败；785 条经本地处理保住了已有完整事实。记录到的离线更新模型调用为 0。该得分和成本只代表这条移植路径。 |
| LoCoMo | A-MEM 作者的 LoCoMo 评分实现与 LoCoMo 数据集自身的分题型评分实现是两套代码。 | 三段对话的 120 题用固定版 A-MEM 作者 F1。每段五类各 8 题，使用本地 Qwen3.5-4B，另存第 5 类修正与历史两种分数。独立的 conv-30 实验只测类别 1、2、4，调用 LoCoMo 对应的评分函数。两项都是子集对照。 |

**核查通过的部分。** 32 题的题面、参考答案、题型和会话边界都与发布数据吻合。两模型的 32 个输入哈希相同，送入读者的 334 处原文都来自提问时已可见的用户消息。27B 的 325 秒包含读取保存证据、模型加载和答题；这轮复用了先前的检索结果。另用 `python -m associative_memory.reproduce verify --rescore` 从原始 LoCoMo 标签复算了 120 题、360 份回答，25 个文件校验通过。96 道可回答题的 F1 为项目检索 42.21、A-MEM 作者实现 19.79、项目记忆配作者读者 31.00。主对照的编码器、证据呈现和读者提示均有差异，动态边权收益需要单独消融。[32 题核查脚本](../../scripts/audit_memconflict_inputs.py) · [LoCoMo 配置及分数](../locomo/three_dialogues.json)

**纠正比较口径。** 若要报告这 32 题的官方指标，已有答案可按同版官方裁判逐题评分并人工复核，单列静态和条件题 AA，同时记录裁判失败时的规则回退次数。若要复现论文表 3，还需核实论文的用户与题目、建库和回答模型、A-MEM 包版本，从官方入口重建记忆，保留按相关度排列的检索项，再汇总三类分数。发布仓库将 A-MEM 列为可选依赖，未锁定其包版本；脚本缺省值本身也无法证明论文运行配置。[MemConflict 的 A-MEM 入口](https://github.com/TaoZhen1110/MemConflict/blob/ec51d5d36e87f7665d1337f3a88cbde95fc2a964/Evaluation/eval_a_mem.py) · [数据扩展提交](https://github.com/TaoZhen1110/MemConflict/commit/f3718daf08f090ce805edd09ea3984bf4a106935) · [LightMem 的 LoCoMo 示例](https://github.com/zjunlp/LightMem/blob/80211869f55e9c2276a7e7f564356d6cb03b7d8c/experiments/locomo/readme.md)

另外有三处复跑时容易忽略。第一，发布数据的完整题键是“用户、会话、题号”；3,750 个完整键压缩为“用户、题号”后只有 228 个不同值。项目的历史排除逻辑使用后者加题目文本，可能连带排除其他会话的不同问题。已存 32 题用完整键核验通过。第二，官方仓库的环境示例给出温度 0.2、最大输出 4,096，本地回答器采用另一套参数；27B 还沿用了 4B 的分词和聊天模板，并显式接受两个结束符。输入一致只控制了证据和提示。第三，32 题的原始结果保存在 Git 忽略的 `runs/`，校验摘要可以验证已有文件；仅克隆仓库仍缺逐题原件。三段 LoCoMo 则另有公开的逐题归档。[本地抽题代码](../../scripts/live_memconflict_predecessor_trial.py) · [官方环境示例](https://github.com/TaoZhen1110/MemConflict/blob/ec51d5d36e87f7665d1337f3a88cbde95fc2a964/.env.example)

## 查看逐题记录

- `conv-26/`、`conv-49/` 和 `conv-42/` 的 `questions.json` 记录三个方法的回答及评分。`index` 是对应对话在 LoCoMo 数据中的零基题号，`qid` 是同一编号的打印格式。答案和引用是模型在原运行中的输出。
- 每段对话的 `configuration.json` 记录检索预算、模型摘要、采样温度及作者实现版本。`memory_graph.json` 记录节点的检索元数据、原文编号、内容边和原状态摘要。恢复原文时按编号读取固定的 LoCoMo 数据。
- `experiments/` 收录 `conv-50` 建边筛选与无内容边对照、引用反馈、选项约束、引文复核、历史候选筛选，以及自建中文数据的 1,440 条逐题检索结果。实验文件内保留相应协议和结果。LoCoMo 记录用题号和证据编号定位原文。

## 复算已存结果

先按[仓库上手说明](../../README.md)安装 `requirements.txt`。从仓库根目录运行以下命令可以校验归档文件并重新汇总每题得分。基础复算无需数据集、模型或显卡。

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m associative_memory.reproduce verify
```

下面三步会下载固定版本的 LoCoMo 和 A-MEM 评分代码，从原始标签重新计算每个答案的分数。另外会检查每个方法的拒答和证据覆盖。

```powershell
New-Item -ItemType Directory -Force -Path 'data/locomo','.local/baselines' | Out-Null
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json' -OutFile 'data/locomo/locomo10.json'
git clone --no-checkout https://github.com/WujiangXu/A-mem.git .local/baselines/amem
git -C .local/baselines/amem checkout --detach f9a173dec325d84fcc97e7828775c7b241c33466
& $projectPython -m associative_memory.reproduce verify --rescore
```

如果已有上游代码目录，在其中签出上述提交即可。程序会检查原数据和评分代码的摘要。记忆评测仍用作者的词项 F1 口径，对抗题以正确拒答为参考，同时保存旧口径 `legacy_f1` 供核对。

## 恢复记忆图并重新生成答案

沿用上述数据和作者代码。按[仓库上手说明](../../README.md)启动 Ollama，下载两个本地模型和固定的分词器。用以下命令核对 `digest`，并与[运行环境](environment.json)中的值核对。模型标签更新后，必须找到匹配版本才能在原协议下运行。

```powershell
(Invoke-RestMethod 'http://127.0.0.1:11434/api/tags').models | Select-Object name,digest
```

安装 A-MEM 的依赖并预下载固定版本的 MiniLM。PyTorch 的安装方式可按本机平台选择，MiniLM 在该评测中使用 CPU。公开的版本记录保留实验时的实际安装版本。

```powershell
& $projectPython -m pip install -r requirements.txt -r .local/baselines/amem/requirements.txt -c benchmarks/reproduction/amem-constraints.txt
$env:HF_HOME = Join-Path (Get-Location).Path '.local/hf-reproduction'
$env:HF_HUB_OFFLINE = '0'
$miniLmSnapshot = & $projectPython -c "from huggingface_hub import snapshot_download; print(snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', ignore_patterns=['onnx/*','openvino/*','*.h5','*.ot','pytorch_model.bin']))"
$miniLmStore = Split-Path -Parent (Split-Path -Parent $miniLmSnapshot)
New-Item -ItemType Directory -Force -Path (Join-Path $miniLmStore 'refs') | Out-Null
Set-Content -NoNewline -Encoding ascii -LiteralPath (Join-Path $miniLmStore 'refs/main') -Value '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
$env:HF_HUB_OFFLINE = '1'

foreach ($conversation in @('conv-26', 'conv-49', 'conv-42')) {
    $run = "runs/reproduction/$conversation"
    & $projectPython -m associative_memory.reproduce prepare --namespace $conversation --output $run
    & $projectPython -m associative_memory.warm_replication_embeddings --run $run
    & $projectPython -m associative_memory.official_replication evaluate --output $run
}
& $projectPython -m associative_memory.official_replication_summary --runs runs/reproduction/conv-26 runs/reproduction/conv-49 runs/reproduction/conv-42 --output runs/reproduction/three_dialogues.json
```

`prepare` 会用固定数据恢复每段对话的记忆图，并对照原始状态摘要。它可以在安装模型前运行。重新生成答案会重新运行作者的建库及回答流程，保留原来的采样温度。主实验的模型请求没有逐题固定生成种子，因此再次推理的答案和分数可能有波动。归档结果的精确复算使用上一节的 `verify --rescore`。

自建中文实验用[根目录的历史使用实验命令](../../README.md#复跑历史使用实验)重新建库和评测。`conv-50` 的冷建库筛选需要先将 `conv-42` 协议恢复到 `runs/official_replication_42`，再运行下列命令。重新生成的结果写在 `runs/`。

```powershell
& $projectPython -m associative_memory.reproduce prepare --namespace conv-42 --output runs/official_replication_42
& $projectPython -m associative_memory.screened_graph_cold_holdout --output runs/screened_graph_cold_conv50
& $projectPython -m associative_memory.cold_content_link_ablation --output runs/cold_content_link_ablation_conv50
& $projectPython -m associative_memory.cold_cited_feedback_trial --output runs/cold_cited_feedback_conv50
```

## 归档后续实验

从含原始运行输出的项目目录运行 `python -m scripts.export_benchmark_results` 可以更新逐题归档和校验清单。继续补充实验时记录题号、模型摘要、配置、评分办法和实际观察到的结果。

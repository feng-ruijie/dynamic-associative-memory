# 实验复现

主实验是固定的三段 LoCoMo 对话，共 120 道题，每道题有三个方法的回答。这里公开回答、分数、证据编号、上下文用量、回答请求摘要和可恢复的记忆图。

| 方法 | 全部题目得分 | 可回答题得分 | 正确拒答 |
| --- | ---: | ---: | ---: |
| A-MEM 作者实现 | 24.49 | 19.79 | 10/24 |
| 本项目的冻结检索 | 41.60 | 42.21 | 9/24 |
| 本项目的记忆配作者回答提示和 MiniLM | 34.80 | 31.00 | 12/24 |

[汇总与固定协议](../locomo/) · [模型和软件版本](environment.json) · [测试记录](test_results.txt) · [文件校验清单](manifest.json)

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

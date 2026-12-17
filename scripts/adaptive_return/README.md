# 按请求调整任务关联

[自适应接续](../../associative_memory/adaptive_session.py) 在同一用户、同一项目的已知任务之间做选择。它从真实的后续选择更新访问历史。每次建议都会重新计算关联特征和五路权重。模型参数固定，系统不会把自己的猜测写回历史。

## 接入

已有 [SessionMemory 示例](../session_return/README.md) 的任务注册、持久化和 `observe` 接口保持不变。可以把以下函数用于已登记任务且记录过用户选择的 `TaskJournal`。时间单位为毫秒。

```python
from associative_memory.adaptive_session import AdaptiveSessionMemory

def propose(journal, project, when, channel, text, margin):
    memory = AdaptiveSessionMemory(journal)
    request = dict(project=project, time=when, text=text, intent="repeat")
    result, trace = memory.suggest_with_trace(
        request, channel=channel, minimum_margin=margin)
    return result, dict(trace.weights) if trace else {}
```

进程内可复用同一个实例。只需要建议时用 `suggest`。用户点名、已固定下一任务或无可用历史时可能跳过排序。候选不足、输入清洗后为空或首选分差过小时保留追问路径。分差是前两名混合得分之比的自然对数，部署时需单独校准。建议不会触发实际任务。确认用户选择后才调用 `observe`。

## 权重如何变化

[数值实现](../../associative_memory/adaptive.py) 为每个请求提取 25 个可见信号，包括距离最近活动的时间、词项匹配差距、入口偏好、历史转移支持和候选分歧。用开发集的折外预测训练 softmax 权重，逐项相乘再相加。可从 `trace.weights` 查看权重，从 `trace.votes` 查看每项任务的五路得分。

| 名称 | 给哪些任务加分 |
|---|---|
| latest | 最近一次访问的任务 |
| text | 与当前脱敏词项重叠度较高的历史请求所属任务 |
| frequency | 根据内容、时间和使用频率判断的任务 |
| dynamic | 原模型综合词项共现、入口和历史转移后选出的任务 |
| return | 仅在最近任务以外的候选中分配分数 |

最后一路在开发集 926 次真实切换且至少有两项旧候选的请求上训练。推理时每条请求都计算五路得分，看不到本次是否切换。历史在最近 30 天、128 条访问、10 个任务内截取。每次请求最多保留 96 个清洗后的词项。文本相似度采用词项重叠，未使用向量模型。训练与回放均保留重复请求。

## 冻结后的结果

数据来自 [AgentLogs 会话表](../session_return/README.md)。原开发集 6,610 次请求中按仓库做五折，固定混合只学截距，自适应混合另学请求信号系数，正则强度按开发集滚动对数损失选择。新留出取自原先排除的工作区，并移除训练仓库。训练与新留出无共同用户或仓库。新留出的 458 名用户中，241 人曾在旧评测的其他仓库出现，历史按工作区严格隔离。

| 新留出口径 | 次数 | 原动态 | 同五路固定 | 自适应 |
|---|---:|---:|---:|---:|
| 全部滚动请求（主） | 5,511 | 83.56% | 83.63% | 84.14% |
| 切回旧任务 | 1,346 | 36.11% | 36.63% | 42.94% |
| 继续当前任务 | 4,165 | 98.90% | 98.82% | 97.45% |
| 短请求（最多 10 个词项） | 1,985 | 77.03% | 77.13% | 77.43% |
| 每个工作区最后一次 | 513 | 89.28% | 89.28% | 89.67% |
| 距上次使用目标至少一周 | 28 | 46.43% | 46.43% | 46.43% |

所有任务都强制选首位，按真实历史任务标识判对。相对原动态改对 96 次、改错 64 次。按 477 个仓库整组配对抽样 10,000 次，增益 95% 区间为 +0.06 到 +1.08 个百分点。相对固定混合净增 28 次，区间为 +0.02 到 +0.99 个百分点。打乱历史关联后自适应降至 80.95%。对短请求，增益区间包含零。

单取词项最相似的任务总计 51.79%，在真实切换子集为 43.39%。该子集依赖正确答案，线上不能提前选择。自适应主要改善了与原模型相比的切换召回，误切换也增加。净增 32 次中，API 渠道贡献 28 次。旧 42,186 次回归中滚动多对 181 次，但每个工作区最后一次少对 13 次。没有证据表明能可靠恢复隔周省略请求的全部执行参数。

## 核验

原始回执和逐条数值保留在 [本轮目录](../../runs/adaptive-association-20261215)。按 `*.receipt.json` 的方法顺序读取 `*.npy`，用 `*.weights.npy` 查逐请求权重，按特征矩阵的 `sizes` 分段读取 `*.votes.npy`。目标索引及分析标记仅存本地。原始哈希标识仍可能被关联，请勿分发。

- `python -B -m scripts.adaptive_return.score` 校验输出并重算统计。
- `python -B -m scripts.adaptive_return.parity` 从历史逐次重算 5,511 次部署决策，核对首选、权重和候选得分。
- `python -B -m scripts.adaptive_return.archive` 校验归档。`python -B -m scripts.current_results --verify` 核对全项目索引。
- 初次生成顺序为 `reserve`、`experts`、`fit`、`predict`。生成步骤会拒绝覆盖已封存输出。两个评测集合均已开分。

[完整报告与成本](../../benchmarks/reproduction/experiments/adaptive-association-20261215.json) · [冻结口径](../../runs/adaptive-association-20261215/locked.json) · [部署参数](../../configs/adaptive-session.json)

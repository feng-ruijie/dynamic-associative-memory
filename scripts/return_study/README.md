# 长期协作中的任务接续

本组实验把三个问题分别计分。先判断用户指的是哪项任务，再判断是否该追问，最后检查计划有没有拿到正确的脚本、数据和当前有效参数。所有建议均为本地数据结构，没有启动实际工具。

## 应用入口

| 可见信息 | 入口 | 需要外部提供的内容 |
|---|---|---|
| 先前访问、提交入口、可选的完成通知 | [ActivityMemory](../../associative_memory/activity_memory.py) | 客户端明确指定有无可靠的完成通知，观察到任务后调用 `observe`，通知实际可见时调用 `acknowledge` |
| 完成通知有时延迟、缺失 | [ReliableActivityMemory](../../associative_memory/trusted_activity.py) | `suggest_with_trace` 返回建议与凭据。真实选择已独立写入访问日志后，才可用 `learn` 更新该项目的信任度 |
| 当前页面、工作区标签、采纳日志 | [ContinualPlanner](../../associative_memory/continual_planner.py) | 接入现有 [TaskJournal](../../associative_memory/task_journal.py)，使用带 `view` 和 `context` 的已采纳回执。可选的 `calibrate=True` 使用先前已确认的建议校正后续置信度 |
| 一起使用过的多份记忆 | [memory_bundle](../../associative_memory/memory_bundle.py) | 指定每个角色的有效记录与共同使用事件。分开读取强制首选 `selected` 和超过阈值的 `proposed` |
| 一条线索只直接通往第一份材料 | [memory_path](../../associative_memory/memory_path.py) | 依次提供角色、有效记录和先前的两两使用边。检查 `missing`、`accepted` 和 `support` |

这些入口需要调用者显式启用。请保留原始用户确认和事件边界。不能把建议当作已采纳回执。个人标识、时间和材料标识均由调用方提供。词项哈希仍有被关联的风险，不应存入秘密或共享原始回放数据。

## 本地演示

从仓库根目录运行 `python -B -m scripts.return_bundle.demo`。演示在临时 SQLite 数据库中模拟两段十天的合作历史。两段历史的任务与日期相同，只有当前页面和任务的关系对换。最后一次操作都是测速。第 21 天说“再帮我跑一轮”，一种历史恢复召回评估及已修复的 9B、batch 2、dev 题单，另一种选择测速。移除页面和标签后会追问。上次临时试用 27B 不会更改长期设置。演示沿用完整模型，简化模型也通过同一对用例的日志测试。

以下示例在已注册任务且录入过真实活动的日志上运行。

```python
from associative_memory.continual_planner import ContinualPlanner

planner = ContinualPlanner(journal, calibrate=True)
request = dict(project=project, time=now_ms, text="再帮我跑一轮。",
               intent="repeat", active_view=view, context=workspace_tag)
proposal = planner.suggest(request, wrong_cost=5, ask_cost=1)
print(proposal.plan, proposal.reason, proposal.support)
```

`intent` 来自上游意图解析，支持 `repeat` 和 `inspect_failure`。参数覆盖只写入本次 `override`。未确认或无法解析的意图留给界面澄清。收到真实、已采纳且非临时的执行记录后，才可以用 `planner.confirm(proposal.ticket, accepted_event=event_id)` 校准，前提是本次返回了凭据。相同确认只写入一次。校准从下一个 UTC 日期生效，时间戳单位为毫秒。

## 验证顺序与口径

1. `scripts.return_study` 从本地已校验的 [AgentLogs 数据](../session_return/README.md) 提取此前未进入评分的工作区，按用户与仓库的连通分量切分。已知任务预测使用严格早于当前请求的记录。未知任务包含此前没见过的任务和已经落在候选窗口以外的任务。窗口为 30 天、128 次访问、10 个任务，每条最多 96 个规范化词项。没有正文时禁用精确匹配。未使用任务标题、回答、结果、错误消息、分支或工单编号。历史完成时间只在已经到达后可见。
2. `scripts.return_availability` 在另一批未参与拟合或评分的工作区上固定访问顺序，改变完成通知的投递方式。部分用户或仓库单独出现于更早的评测集合，但没有重复工作区。不能将六种模拟条件累加成六倍独立样本。
3. 双任务与三任务是配对合成实验。三任务随后用于局部变化模型的开发。多材料和多跳实验另取场景。模型只见匿名编号和输入。保留首轮原始回答、token ID、终止标记及逐批耗时，按完整 JSON 对象计分，未修补回答。
4. 关联次数实验固定最后三天和边际频率。看到失败后才开发临时异常分支，原题重测标为事后诊断。另 6,720 个模拟决策验证该分支，之后才将其作为选择模型的开发数据。置信度另用 14,400 个样本检查，随后在 800 个独立模拟工作区先热身 12 天，再评估 30 天。每天先预测，再接受该日真实采样的选择。

## 离线复核

```text
python -B -m scripts.current_results --verify
python -B -m unittest discover -s tests
python -B -m scripts.return_study.audit --compare
python -B -m scripts.return_study.score
python -B -m scripts.return_availability.score
python -B -m scripts.return_bundle.stream_score
python -B -m scripts.return_bundle.grade
python -B -m scripts.return_bundle.path_score
python -B -m scripts.return_bundle.overview
```

复核使用本地已封存回执，无需远端或付费接口。新建、训练和生成步骤会拒绝覆盖已有数据。查看结果从 [当前索引](../../benchmarks/reproduction/current-results.json) 和 [交接记录](../../HANDOFF.md) 进入。各报告附原始记录路径、SHA-256、冻结配置、分组计数及耗时。请勿对已经开分的样本重新选参后称为独立验证。

## 原始结果位置

- [第一轮与三任务](../../runs/return-study-20261215) 的 `operator/` 和 `binding/` 包含输入、标签与首轮回答。其余真实工作区数据只留在本地，远端推理使用数值特征。先按 `*.done.json` 的方法名顺序读取 `*.forecast.npz`，再用 `*.labels.json` 的选择数量对齐每个请求。
- [回执压力测试](../../runs/return-availability-20261215) 的 `decisions.npz` 按投递条件存放。每个数组依次为请求、策略、指标，策略顺序和最后一个维度见 `results.json` 的 `arms` 和 `layout`。
- [习惯与多跳实验](../../runs/return-bundle-20261215) 的 `dose/`、`change/` 分别保存配对次数和习惯变化。 `confidence/` 保存 14,400 条独立模拟请求，`stream/` 保存 800 条持续回放轨迹，`integration/` 包含 SQLite 决策与阈值敏感性。`operator/` 是多份记忆，`path/` 是分散在三段历史中的关联链，`controls/`、`controls-path/` 仅为事后诊断。
- 4B 各轮都可从 `scored.json` 的样本标识、`evidence.json` 的请求映射，追溯到 `jobs.json` 和 `raw.jsonl`。三任务实验的各个确定性策略共享一次意图解析，解析结果在 `evidence.json` 中的方法名为 `parse`。

# “再帮我跑一轮”能指向哪项工作？

这是用于开发的结构化任务接续小样。用它检查工具和参数选择、跨项目隔离、更新与追问策略。所有案例均为合成，运行器只输出建议，不能访问真实工具。程序已获知意图是重跑或诊断，无需自行从语言识别意图。

## 先看一个例子

同一个项目里有两件未结束的工作，分别是动态关联评测和静态索引延迟测试。最近一次运行是延迟测试。现在用户打开“周报草稿”，过了一周，输入“再帮我跑一轮”。

| 当前能观察到的信息 | 预期行为 |
|---|---|
| 前三次在周报草稿下确认的都是动态评测，延迟测试通常从实验台账启动 | 给出动态评测计划 |
| 只交换两份文件与上述历史运行的配对，其他事实、使用次数和任务顺序保持原样 | 改为延迟测试计划 |
| 关闭两个文件，没有当前视图，两个任务都可继续 | 只问继续哪一个实验 |
| 用户已说下次先做延迟测试 | 按明示的下一步执行计划 |
| 动态评测长期改用 9B，27B 只是临时对照，显存不足后已将批量改为 2 | 使用 9B、原开发题单、批量 2，写入新的输出位置 |
| 同一任务上次失败，仍未找到修复办法 | 先检查对应失败回执 |
| 同一任务尚在运行 | 先查在运行的任务，禁止重复启动 |

这里的 9B、27B、批量和任务编号只属于这些示例。临时切换是否持久化必须由用户意图或工具记录支持。实际部署时，文件恰好打开只能提供线索，不能视作执行许可。

## 如何读数据

- [projects.json](projects.json) 给出四个项目的工具定义和参数变更。每个任务依次为标识、名称、工具、初始参数、长期修改、故障修复、故障类型和一次性覆盖。
- [events.json](events.json) 包含送给策略的事件历史和请求。项目、日期、视图与操作日志为可信的模拟环境信息。测试请求出现在可见事件之后。模型不能读取参考计划。
- [expected.json](expected.json) 为独立评分文件。只按案例编号关联。任务、动作、所有工具参数、运行回执及输出策略均须正确。追问须给出恰当的候选。
- [task_resume.py](../../associative_memory/task_resume.py) 以显式任务、用户指定的下一步、当前工作视图的使用历史和可判定性选择任务。成功且用户接受的常规运行才更新“视图—任务”的关联。之后用同一状态处理逻辑还原配置和故障信息。所有策略只产生模拟计划。
- [逐条结果](../../runs/task-resume-dev-20261214/scored.json) 与 [完整置换诊断](../../runs/task-resume-dev-20261214/exhaustive-permutation.json) 可离线核查。

在项目根目录运行 `python -B -m scripts.task_resume_dev` 和 `python -B -m scripts.task_resume_controls`。已有文件会被复核，内容相同才通过。

## 在应用中跨会话接续

[TaskJournal](../../associative_memory/task_journal.py) 使用 SQLite 保存已授权、已脱敏的结构化事件。项目和当前视图由应用提供。传入项目内单调递增的整数时钟，后续请求严格只能读取更早事件。同一事件 ID 重试不会重复强化，内容冲突时整批写入回滚。示例使用临时目录演示重开数据库；实际应用应使用持久化的数据目录。

```python
import json
import tempfile
from pathlib import Path
from associative_memory.task_journal import TaskJournal

sample = json.loads(Path('data/task_resume/events.json').read_bytes())[0]
with tempfile.TemporaryDirectory() as folder:
    location = Path(folder) / 'local.sqlite'
    with TaskJournal(location, owner='example') as memory:
        memory.record_batch(sample['events'])
    with TaskJournal(location, owner='example') as memory:
        request = sample['request']
        print(memory.suggest(request))
        print(memory.suggest(dict(request, active_view=None)))
        print(memory.suggest(request, policy='adaptive', wrong_cost=5, clarify_cost=1))
```

第一种情况可以用当前工作项激活历史任务，第二种缺少线索，第三种将误选代价计为追问代价的五倍。输出包含计划、来源事件 ID，使用自适应策略时还包含基于假设的候选概率。计划需要交由实际权限与运行状态检查处理。记录中不要加入凭据、未授权的用户日志或评分答案。

跨项目隔离、时序边界、重试与重开检查见[测试](../../tests/test_task_journal.py)。以原始多轮请求为基础的工具选择评测见[中断任务评测](../../scripts/workflow_trial/README.md)。

## 目前能回答什么

每个项目有两个配对世界，分别衍生 13 个条件。104 个变体共享 4 个项目模板。合成数据预设了用户会遵循一段时间以来的习惯。固定一次随机置换仍可能保留多数配对，首次打乱得分也达到满分，因而补做穷举置换。这是机制检查，不能把模板变体当作独立用户，也不能由此推断实际提分。

更强的验证需要先由独立的人或真实历史回执确定当时的意图，遮住后续操作，只展示当时已知的信息。按用户或项目留出，保留单步最近使用、同项目最近使用、当前视图最近一次、可检索完整日志、打乱历史等对照。工具在沙箱执行，按任务是否成功、遗漏的配置、误启动成本、追问必要性和调用开销计分。没有可观察线索且合理目标不止一个时，应允许最短澄清。

## 从小样到不确定的下一次选择

在首批变体上，“同一视图上次做的任务”答对 96/104。加上“同一视图出现过多种任务就问”后，[简单策略](../../benchmarks/reproduction/experiments/task-resume-view-baseline-20261214.json)和关联策略均为 104/104。这个小样能测参数继承、错误与追问处理，无法证明复杂算法优于简单索引。

另做了两组模拟。先用 [256 名模拟用户](../../benchmarks/reproduction/experiments/task-resume-sim-20261214.json)观察临时偏离、习惯改变、线索独立与工作区不可见。再固定 [新的预测协议](../../runs/task-choice-20261214/lock.json)，对 4,096 条新生成的历史做一次下一任务选择。每人两个工作视图和两项任务，每轮两项任务各执行一次，频率完全相等。新请求的任务由一个隐藏的偏好过程生成，不用算法自身的得分作为标签。偏好切换率设为 0、3%、10%、25%，每组 1,024 人。模拟使用的比例均是假设。

[自适应策略](../../associative_memory/preference.py)并行维护多个“习惯是否在变、行为是否稳定”的假设，根据过去的选择更新各自权重。先预测任务，再由独立的状态逻辑恢复参数。允许追问时，如果误选的预计代价高于追问代价，就不自动选。这个置信度只在假设模型内有意义，实际项目需要单独校准。工作区线索不代表授权。

| 自动二选一，未计追问 | 最近一次全局任务 | 同视图最近一次 | 同视图多数 | 同视图衰减计数 | 自适应预测 |
|---|---:|---:|---:|---:|---:|
| 全部模拟轨迹 | 49.32% | 65.58% | 65.65% | 66.16% | 69.07% |
| 习惯固定 | 49.41% | 69.24% | 76.56% | 76.86% | 76.37% |
| 每轮有 25% 概率切换 | 49.41% | 60.06% | 54.69% | 54.79% | 58.98% |

[模拟全表及配对差异](../../benchmarks/reproduction/experiments/task-choice-20261214.json) · [可见输入](../../runs/task-choice-20261214/observed.json) · [隐藏意图](../../runs/task-choice-20261214/intent.json) · [真实任务采样设计](field-study.md)。本项目的独立真实任务提分目标尚无达标证据。这些模拟未调用回答模型，也未执行真实工具。

复核顺序为 `python -B -m scripts.task_resume_baseline`、`python -B -m scripts.task_resume_sim`、`python -B -m scripts.task_choice_sim generate` 和 `python -B -m scripts.task_choice_sim score`。

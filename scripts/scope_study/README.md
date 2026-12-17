# 跨天任务、有效期与独立反馈

本轮在现有 [TaskJournal](../../associative_memory/task_journal.py) 上增加了可选接口。默认任务接续逻辑保持原样。模块只构建计划，不会发起执行。

## 三种入口

- [ScopedPlanner](../../associative_memory/scoped_planner.py) 记录用户认可的作用范围、开始时间和持续天数。优先处理显式点名、下一次固定任务、当前页面约定、项目约定。无有效约定才使用同一页面的实际采纳记录。
- [TrialAwarePlanner](../../associative_memory/trial_planner.py) 多保留一个区分。按临时安排执行的操作先不强化日常习惯。试用结束后，在没有独立确认时追问。如果用户自行选择了试用项，才恢复它的试用证据。遇到用户选择不稳定的环境，首次确认可能仍然是例外。
- [Retention](../../associative_memory/retention.py) 用于一次已知试用到期后的跟踪。它同时估计偏好和选择可靠性，跨日更新。默认门槛 0.80，并要求至少有一次独立确认。0.57 是使用模拟数据校准的高覆盖率对照，不能视为执行许可。

## 最小示例

```python
from associative_memory.task_journal import TaskJournal
from associative_memory.scope_memory import Edit
from associative_memory.trial_planner import TrialAwarePlanner
from associative_memory.session_recall import DAY

with TaskJournal(":memory:", "demo") as db:
    planner = TrialAwarePlanner(db, offset_minutes=480)
    for task, model in (("A", "4B"), ("B", "9B")):
        db.record(dict(id=task, project="project", task=task, time=0,
                       kind="register", tool="measure", config={"model": model}))
    planner.record("project", source="scope-1", when=5*DAY, view="评测页",
                   target="B", effect=Edit("window", "page", 7))
    for d in range(1,12):
        db.record(dict(project="project", id=f"use-{d}", task="A" if d<5 else "B",
                       time=d*DAY+1, view="评测页", kind="run", status="ok",
                       run_id=f"run-{d}", accepted=True))
    request = dict(project="project", time=12*DAY, intent="repeat", active_view="评测页")
    print(planner.inspect(request))
```

这里的七天从发布当日算起。到期后会返回 `confirm_after_trial`。只在获得用户实际独立选择后追加对应回执。程序没有把自己的建议当作一次成功。可通过 `withheld`、`reinstated` 和 `waiting` 检查哪些证据受到影响。

### 接入语义

时间单位为毫秒。日界按 `offset_minutes` 指定的固定时差计算，示例为东八区。只允许看请求时刻之前的记录。临时设置叠加在长期设置上，到期后回到仍然有效的前一层。撤销某一范围的设置会使该范围内旧设置失效。显式目标任务已不可用时会追问。失败未修复和正在运行的任务仍按原状态机给出检查建议，单次参数覆盖不会改写长期默认。

`Edit` 允许 `set`、`window`、`clear`、`once`、`ignore`、`unclear` 和 `invalid` 等操作。前面三类需要 `page` 或 `project` 范围，只有 `window` 携带正整数天数。`use` 来自已采纳的运行回执。未明确或解析无效时保守追问，后续明确指令可以解除歧义。任务 ID 和页面由客户端提供，生成模型只负责解释指令，业务侧应在独立确认后再持久化。没有开启用户数据采集。

## 复核

[实验目录](../../runs/association-scope-20261215) 中的每个生成阶段保留输入、标签、请求映射、锁文件、完整原始 token ID、首轮输出以及运行日志。按 `evidence.json` 中的 job 连接 `jobs.json` 和 `raw.jsonl`。这些是受控合成任务，正式参考答案在本地单独评分。分组及结论见[报告](../../benchmarks/reproduction/experiments/association-study-20261215.md)。

```text
python -B -m scripts.current_results --verify
python -B -m unittest discover -s tests
python -B -m scripts.scope_study.score hold
python -B -m scripts.scope_study.replay_score
python -B -m scripts.scope_study.checkpoint
python -B -m scripts.scope_study.timebox
python -B -m scripts.scope_study.feedback_score
python -B -m scripts.scope_study.feedback_live
python -B -m scripts.scope_study.noise_score
python -B -m scripts.scope_study.replicate_score
```

在 Windows 上按项目约定使用 Python 3.13 的绝对路径。上述复核不需要付费 API 或 GPU。实验生成和训练脚本使用不可覆盖的记录，新研究请使用新的样本与输出目录。`workspace_score` 只适用于将来另行完成的全量对照。当前截止点仅用 `checkpoint` 和 `timebox` 核查已齐的主对照。

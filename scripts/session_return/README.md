# 用开发者后续请求验证跨任务联想

这项自建评测问的是：只看一条后续请求、它的提交入口和此前的工作历史，能否选出它属于哪项已知任务？原始平台已经记录了任务归属，所以可以遮住当前任务 ID，再把预测和当时实际归属对照。它衡量的是找回任务这一步，未评估完整工具执行或用户满意度。

## 数据和隔离

原始数据为 Jonan Richards 等人的 [AgentLogs 公开会话表](https://huggingface.co/datasets/risenlab/agentlogs/tree/1.0-20261008/agent_sessions)，版本 1.0-20261008，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用。[数据卡](https://huggingface.co/datasets/risenlab/agentlogs)及[会话字段](https://huggingface.co/datasets/risenlab/agentlogs/blob/main/docs/schema/agent_session.md)说明了原始记录的范围。我们对它做了筛选、词项脱敏、按时间重放和闭集预测。这是项目自己的评测协议。

- 读取会话表共 635,886 行。保留工作流仓库、数值用户 ID、user 类型、任务、创建时间和请求均可用的 226,320 行，再排除脱敏后没有可用词项的 760 行。未读取工具执行日志和回答。原始数据可能包含自动提交的请求。
- 将 URL、账号引用、数字、长十六进制标识等移除，只用前 96 个规范化词项的哈希值。保留相对时间、提交渠道和脱敏后的历史任务标识。哈希不能保证匿名性，勿对外分发逐行材料。只有数值特征、推理参数和预测程序上传到授权的远端机器。
- 同一用户和仓库构成一个工作区。用仓库哈希切分，再从开发集移除也在留出集中出现过的用户。开发集 667 个工作区、6,610 次请求，留出集 3,844 个工作区、42,186 次请求。两组无共同仓库或用户。
- 每次预测只看到严格早于该请求的历史。按最近 30 天、最多 128 次交互和最近 10 项任务形成候选。仅评已有任务的后续请求，且必须至少有两个候选。相同时间戳的记录一起预测再写入。预测和判对与否都不能作为用户反馈写入。
- 参与选择的是当前请求脱敏词项和入口，以及此前各任务的记录。当前任务 ID、PR 号、分支、未来回执、之后的活动均不能输入。只有在预测之后才接受实际发生的选择，形成后续历史。当前是否属于可评样本由评分侧确定。

## 方法

[SessionRecall](../../associative_memory/session_recall.py) 维护按工作区隔离的短期与长期访问轨迹。内容基线包含文本、入口和时间线索；频率基线再加历史次数、衰减频率与活跃天数。动态模型额外累积当前词项与任务的共同出现、入口和任务的偏好关系、跨任务转移和访问间隔。三个模型均用开发数据按仓库做五折验证，使用相同容量的梯度提升排序器。置换仅打乱新增关联信号中的任务对应关系，保留静态证据和计数。另有最近一次、单纯历史文本匹配和线性模型。

[预先冻结的评分口径](../../runs/agent-session-return-20261215/locked.json)以每个工作区最后一次符合条件的请求为主，按实际任务 ID 判断首选。滚动分析单列全部请求。配对区间分别按仓库和用户整组重采样 10,000 次。时距和是否切回旧任务依赖正确答案，只能用于事后分析，不能在预测时直接选用相应策略。

## 结果

| 评测口径 | 请求数 | 最近一次 | 内容与时间 | 再加频率 | 动态关联 | 打乱关联 |
|---|---:|---:|---:|---:|---:|---:|
| 每工作区最后一次（主） | 3,844 | 87.64% | 87.77% | 87.77% | 88.27% | 87.51% |
| 全部滚动请求 | 42,186 | 76.04% | 78.82% | 78.97% | 80.36% | 78.82% |
| 不超过 10 个词项 | 14,375 | 72.67% | 75.84% | 76.10% | 77.29% | 75.67% |
| 距目标上次出现至少一周 | 387 | 27.65% | 28.17% | 27.91% | 28.42% | 28.42% |

主比较相对频率基线改对 33 次，改错 14 次。净增 19 次，即 +0.49 个百分点，按仓库分组的 95% 区间为 [+0.16, +0.84]。按用户分组结论相近。滚动净增 586 次。切回非最近任务的 10,107 次中多对 682 次，继续最近任务的 32,079 次中少对 96 次。短指令中动态比频率多对 171 次。

需要特别注意三个边界。第一，最后一次请求的“沿用最近任务”比例很高，绝对增益有限。第二，隔周仅多对两次，纯文本最相似策略在这个子组有 37.73%，高于当前动态组。第三，切回旧任务时动态模型虽优于频率组，首选也仅对 20.88%，纯文本匹配为 32.78%。在预测前无法知道用户是否要切换，不能挑选有利组代替主成绩。

[事后敏感性分析](../../benchmarks/reproduction/experiments/session-cue-sensitivity-20261215.json)保持已训练的模型不动，每次仅替换一组输入。置换任务转移信号使主口径下降约 0.60 个百分点。置换词项关联使滚动口径下降约 0.94 个百分点、短指令口径下降 1.06 个百分点。这些变化涉及互相关联的变量，不能简单相加或直接解释为因果效应。

## 本地接入

[SessionMemory](../../associative_memory/session_router.py) 使用 [TaskJournal](../../associative_memory/task_journal.py) 的用户、项目边界和已登记任务；用整数毫秒时间。先登记任务，之后只在用户实际选定或继续了某项任务时调用 observe。不能把系统的推荐当作用户的选择。词项哈希按工作区加盐，仍应在传入前去除敏感信息。已有明确目标或指定的下一项任务时，直接交给状态处理逻辑。推荐重跑之前先检查失败记录、运行状态和有效配置。

```python
from associative_memory.session_router import SessionMemory
from associative_memory.task_journal import TaskJournal

with TaskJournal("project.sqlite", owner="local-user") as journal:
    journal.record_batch([
        dict(id="register-a", time=1, project="demo", kind="register", task="recall",
             tool="evaluate", config={"model":"4B","batch":2}),
        dict(id="register-b", time=2, project="demo", kind="register", task="speed",
             tool="measure", config={"target":"index"}),
    ])
    memory = SessionMemory(journal)
    memory.observe("demo", visit="v1", when=1000, task="recall",
                   channel="editor", text="检查多轮召回")
    memory.observe("demo", visit="v2", when=2000, task="speed",
                   channel="review", text="测索引耗时")
    request = dict(project="demo", time=3000, text="再测一轮召回", intent="repeat")
    print(memory.suggest(request, channel="editor", minimum_margin=1.0))
```

示例中旧任务只出现过一次，输出为澄清请求。模型给最近的测速任务打分较高，即使当前用词更接近召回评测。这个例子提醒我们保留用户确认。示例中的分差仅用于演示。模型输出是排序分数，不能当作概率或执行许可。部署前需在应用自己的数据上校准追问门槛。已确认的任务若仍运行或失败未修复，状态机给出检查或诊断建议。当前实现不决定是否应该新建任务，不自动提交作业。训练数据来自云端编程任务，未验证在其他产品里的分布迁移。

## 离线核验

保留本地缓存时运行 `python -B -m scripts.session_return.verify`、`python -B -m scripts.session_return.report`、`python -B -m scripts.session_signal_check` 和 `python -B -m scripts.verify_session_router`。前两项核对远端预测与评分，后两项复核信号贡献与部署排序器。全部 42,186 个首选与远端封存结果一致。CPU 训练和预测无需生成模型、外部推理或付费 API。

[主结果](../../benchmarks/reproduction/experiments/agent-session-return-20261215.json) · [部署一致性](../../benchmarks/reproduction/experiments/session-router-parity-20261215.json) · [权重及来源](../../configs/session-return.json)

# AgentOS Memory V1

记录经过确认的项目活动，在下一次只说“再帮我跑一轮”时，给出可核对的任务、参数、材料或追问。所有接口只返回数据。宿主程序负责身份认证、读取权限、执行授权和工具调用。

## 体验

直接打开 [离线回放](../output/v1/agent-memory.html)。其中 152 个状态由本地引擎预先计算，场景使用独立虚构记录。点击「交换历史配对」后，任务频次、请求、页面和标签保持不变，变化的是过去每个标签与任务的对应关系。可以检查推荐是否随之改变。

需要输入自己的短句时，在仓库根目录运行以下命令。安装 wheel 后，在其他目录也可使用。要求 Python 3.11+ 和 NumPy。服务只监听 127.0.0.1，每次用示例记录重建独立的内存库，Ctrl+C 停止。

```powershell
python -m pip install .\output\v1\agentos_memory-1.0.0-py3-none-any.whl
python -m agentos_memory demo --open
```

## 最小接入

```python
from agentos_memory import AgentMemory, Request

day = 86_400_000
with AgentMemory("work.db", owner="alice", offset_minutes=480) as m:
    for task, title in [("eval", "记忆评测"), ("speed", "性能测试")]:
        m.remember("lab", id="new-" + task, time=0, kind="register",
                   task=task, title=title, tool="bench", config={"model":"4B", "workers":2})
    for n in [1, 2, 3, 4]:
        for tag, task in [("retrieval", "eval"), ("gpu", "speed")]:
            m.remember("lab", id=f"{tag}-{n}", time=n*day, kind="choice",
                       task=task, view="desk", context=tag, accepted=True)
    q = Request(project="lab", time=11*day, view="desk", context="retrieval",
                text="再帮我跑一轮，这次并发 4")
    result = m.suggest(q)
    print(result.plan, result.evidence)
    assert result.task == "eval" and result.plan["arguments"]["workers"] == 4
    assert m.suggest(Request("lab", 12*day, "再跑一次", "desk", "retrieval")).plan["arguments"]["workers"] == 2
```

时间为非负 Unix 毫秒，示例用纪元起点简化。按实际观察顺序写入，同项目内时间不能倒退，同一时刻按插入顺序记录。请求只读严格早于自身的事件。每个线程和用户使用独立句柄，用户与项目构成隔离范围，客户端应校验二者。事件 ID 在该范围内唯一，相同数据重放不会重复计数，冲突 ID 拒绝写入。`record_batch([...])` 对一个用户的整批操作提供原子性。

## 宿主提供什么

|记录类型|主要字段与语义|
|---|---|
|`register`|稳定的 `task`、`tool` 和 `config`，可选 `title`、`aliases`、有序的 `roles`。注册标识不能复用。|
|`choice`|任务、`view` 和 `context`。只对确实采用的选择传 `accepted=True`。临时安排加 `once=True`。展示、候选曝光和模型自己的建议都不能作为采纳。|
|`run`、`finish`|指定 `task`、唯一 `run_id` 和 `status`。异步流程以 running 开始，以 ok 或 failed 结束。失败传入已脱敏的 `error`。同一活动选择一条行为反馈来源，避免把选择与成功重复上报。|
|`repair`、`set_default`|更新 `patch`。修复必须指向最新失败的 `run_id`。临时参数传给请求的 `override`，不会写入长期配置。|
|`pin_next`、`cancel`|指定 `task`。只有宿主确认消费时，才在对应的 run 或 choice 上加 `consumes_next=True`。取消的任务从候选池移除。|
|`scope`|用 `op=set/window/clear` 和 `scope=page/project` 指定范围。页面限定需要 `view`，设置和窗口需要 `task`，窗口还需要正整数 `days`。当天计第一天。试用期内的采纳先隔离，到期后相同场景的自主选择可恢复其权重。|
|`resource`、`link`、`retire`|先登记材料的 `ref`、`role`、`value`。将任务连到首个角色，再用 `source`、`destination`、`accepted=True` 记录相邻角色联用。撤回传材料 `ref`。|
|`fact`、`forget`|按 `ref` 保存最新 `text` 或撤回，`recall(project, before=..., text=...)` 查询有效事实。撤回只改变后续可见性，历史事件仍保存在 SQLite 中。|
|`files`|传 `paths`、可选 `deleted` 和 `accepted=True`。调用 `companions(project, before=..., seed=...)` 获取相关文件。至少有 200 次有效记录和 10 条活动路径才产生候选。|
|`complete_visit`|用 `visit` 标注已确认的 choice 结束时间。需要会话预测时，choice 提供 `channel`，创建句柄时根据回执可用性显式设置 `completion_feed=True/False`，再调用 `forecast_activity(request)`。|

## 如何处理结果

- `propose` 表示候选执行计划。请校验任务、工具白名单、参数范围和当前权限，取得确认后由宿主执行。接口无命令执行入口。
- `check` 表示上一轮仍在跑，`inspect` 指向一次实际失败，`status` 只报告状态。`clarify` 时展示 `result.question`，收到明确选择后可传 `Request(task=...)`。
- `result.evidence` 是行为或材料见证，`state` 为状态事件，`diagnostics` 含更多轨迹，`ranking` 是排序分值。不得将分值当作已校准概率。取 `result.to_dict()` 可序列化。
- `compare(q, policies=("latest","decay","v1"))` 对比同前缀决策。`resolve_choice(q, task=..., materials=...)` 让外部检索器使用相同的状态检查，材料由外部完整提供。
- 默认使用本地短句规则与词项重叠。对否定、转述和不确定请求优先追问，可能漏解复杂请求。明确的 `intent`、`task`、`override` 属于受信输入，不能让任意生成文本直接填入。时区为固定 UTC 偏移，未自动处理夏令时。库文件未加密，须按宿主数据策略保护、保留和清理。

## 可选本地模型

```python
from agentos_memory import AgentMemory, Dense, SYSTEM_PROMPT, model_classifier, preference_fields

# generate(prompt) 由宿主实现，返回 (首轮原文, 是否正常结束)。
# encode_many(texts) 返回按输入顺序排列的二维浮点向量。
def open_memory(path, owner, generate, encode_many):
    return AgentMemory(path, owner, classifier=model_classifier(generate),
                       similarity=Dense(encode_many, name="local"))

def parse_change(text, generate):
    return preference_fields(text, generate)
```

复查研究配置时，模型系统消息取 `SYSTEM_PROMPT`，用户消息使用回调收到的完整字符串。4B 用 BF16、贪心、关闭思考，输出上限 2048，输入和预留输出共 16384，不截断输入。正常结束才解析。偏好回调只返回 op、scope、days，宿主校验作用对象和页面，确认后再落库。invalid 或 unclear 应追问。不要把聊天密钥、原始隐私信息或可执行命令写入示例库。

正式分数来自冻结的 `associative_memory.v1`，带前置保守规则的 `agentos_memory` 和默认离线演示单独检查。默认包不含模型权重，也不会自动访问外部模型。完整协议和对照见 [研究报告](../output/v1/report.md)。

## JSON 行接口

启动 `python -m agentos_memory stdio --db work.db --owner alice --offset 480`。每行一个 UTF-8 JSON 对象，每行一份独立响应。建议把客户端的请求 ID 与响应顺序绑定。仅供受信任的本机宿主使用。

```json
{"op":"append","events":[{"id":"t1","project":"demo","time":1,"kind":"register","task":"eval","tool":"bench","config":{"workers":2}}]}
{"op":"suggest","request":{"project":"demo","time":2,"text":"再跑一轮"}}
```

还支持 `compare`、`recall`、`companions`。部署前先用 `python -B -m unittest discover -s tests -p test_v1_api.py` 检查基本契约。

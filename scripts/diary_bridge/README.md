# AgentOS 项目日记导入

[独立安装包](../../output/diary-bridge/agentos_memory-1.0.1-py3-none-any.whl) · [修复前后核验](../../output/diary-bridge/report.md) · [解析器](../../agentos_memory/diary.py)

## 支持的数据

适用于可信 Agent 导出的中英文项目日志。结构化字段必须能直接在原文中找到，任务、工具、材料角色和配置遵循已声明的格式。普通聊天中隐含的任务名、未明示的配置、任意叙事文本不在此接口的保证范围内。未知记录或不合法的外键会使本批失败，原日记交给宿主复核。建议先用独立数据库试导入，避免往历史库重复写一份。

每个 JSONL 对象表示一个时间点，包含字符串 content 和 stamp（ISO 时间，缺少时区时按 UTC），也可以改用整数毫秒 time。可选 key 是流内不变的来源标识。每个事件按原文顺序占用一毫秒，相邻条目需为此留下间隔。导出时用换行隔开记录，可避免标题中的句号产生歧义。

- 任务声明依次写明编号、标题、单个工具名、JSON 对象和可选角色列表。不能重复配置键。角色不能覆盖已有参数。
- 明确的采纳格式为 `accepted 页面 [标签] → 任务`，一次性选择使用 `once`。资源使用 `角色 编号=值`，连线使用 `link: 来源 → 目标`。必须先有任务及材料。
- 运行回执使用 `任务 running 运行编号`、`任务 failed 运行编号 错误` 等。修复必须匹配当前失败，例 `job repair r1 {"workers":2}`。成功的展示不自动产生采纳记录。
- 偏好以 `页面 任务编号 指令原话` 记录，页面和任务编号各占一个词。仅把指令原话交给选择范围与期限的模型。未提供分类时记录为不明确，拒绝替用户指定偏好。
- 来源键在相同 stream 下应保持不变。重放相同内容与相同偏好回执时不重复计数。变更原文或分类会触发冲突，后续修改应作为新的事件追加。

## Python

```python
from agentos_memory import AgentMemory, Request
from agentos_memory.diary import Entry, import_diary

journal = [
    Entry("first", 100, '登记任务 exp 记忆测试 evaluate {"workers":2} + script,source'),
    Entry("materials", 200, 'script runner=eval.py。source data=test.jsonl'),
    Entry("use", 300, '联用：exp → runner, runner → data'),
]
with AgentMemory(":memory:", owner="student") as memory:
    assert import_diary(memory, "lab", journal) == 5
    assert import_diary(memory, "lab", journal) == 0
    result = memory.suggest(Request("lab", 500, "再帮我跑一轮"))
    print(result.plan)
```

需要解释偏好时可传 `generate` 回调，签名为 `generate(prompt) -> (首轮原文, 是否正常结束)`。也可以先用 `parse_diary(...)` 取得批量工作计划，将 `plan.instructions` 中的问题独立分类，最后用 `memory.record_batch(plan.resolve(responses))` 提交。解析器不请求 API，无执行工具权限。

## 命令行

```powershell
python -m pip install .\output\diary-bridge\agentos_memory-1.0.1-py3-none-any.whl
python -m agentos_memory.import_log --db work.db --owner alice --project lab day.jsonl
```

加 `--prompts` 只列待分类的偏好，不写入事件。使用原文件和 `--receipts answers.jsonl` 再次调用以提交，回执每行需有 id、text、finished 三个字段。未指定回执时，偏好标为需要确认。宿主应校验来源与归属，不能将任意用户输入当作已验收的执行日志。

## 实验复核

运行 `python -B -m scripts.current_results --verify` 核验归档，`python -B -m unittest discover -s tests -p test_diary_bridge.py` 单独复核导入器。首次格式检查时遇到多句偏好，留在 `runs/diary-bridge-20261217`，未发起生成。修复语句边界后统一重建，保存在 `runs/diary-bridge-20261217-r2`。独立生成的主结果使用所有 600 条已见请求。原始事件只在事后用于核对，不能把本次格式兼容测试当作独立用户泛化实验。

# V1 与 LightMem 同源日记复跑

[结果和限制](../../output/diary-replay/report.md) · [原始目录](../../runs/agent-memory-replay-20261216/) · [事前固定的输入与方案](../../runs/agent-memory-replay-20261216/policy.json)

## 仅核验

在项目根目录运行 `python -B -m scripts.current_results --verify`。独立检查新旧 token 统计分别运行 `python -B -m scripts.v1_replay.recount`、`python -B -m scripts.v1_replay.recount --old`。本地需要与实验相同的 Transformers 5.2.0 和已归档的分词器。核验不加载生成模型，不调用 API。

- 原任务为同一份 600 题自建协作基准，50 个配对项目、100 段历史。日记写入模型只接收日期和当天原文。写入先于查询，查询之间不反馈。原版保留了用户确认的结构化事件，新增日记版通过独立 4B 写入器提取事件。
- 逐日首轮输出见 writer/raw.jsonl。解析异常保存在 parse-errors.json，状态校验失败见 rejected.json。各天的输入按任务键关联到 writer/jobs.json、writer/evidence.json。没有重试、补写或修正字段。
- 对照前端控制组在 control 目录，日记的偏好识别在 edits 目录，两次独立向量编码分别在 control-vectors 和 diary-vectors。LightMem 两组使用此前已归档的同源日记检索结果，两组均重新回答。read 下保存全部 2,400 次生成、候选证据和输入，统一题单的候选项取原研究 matched/options.json。
- 原生完整计划与共同读取器的记忆选择分开计分。后者只比较任务编号、全部三项材料或明确追问。原生生成的建议不进入共同读取器。第一轮数据没有因新结果发生变化。日记版适配器在已见题集上暴露出登记失败，需将这一失败和原有结构化接口的表现分开报告。
- 新运行需在另一独立目录冻结方案和输入。执行顺序为 ingest、rebuild control、逐日抽取与原版前端、rebuild preferences、偏好解析、rebuild bank、两组向量编码、compare --build、统一生成、compare、recount、account、audit、report、archive。不要在已归档目录重复发起任何模型调用。

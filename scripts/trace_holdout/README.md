# 从一次成功使用到下一次检索

本轮把历史回复和当时一起取回的发言关联起来。新问题可以通过语义相似的旧请求找回经验，也可以通过直接检索命中的原文激活经验。用户的查询、工具工作流、参考答案是三类不同信息；只有已发生的可见交互能建立关联。

## 应用层接入

[ExperienceMemory](../../associative_memory/experience.py) 是既有 Retriever 和 Store 上的可选接口。传入已创建的动态 run 和当前检索器。普通查询只读，真实用户采纳后才提交一条支持事件。调用方保管任务边界、信息权限和执行许可。

```python
from associative_memory.experience import ExperienceMemory

memory = ExperienceMemory(retriever, run_id)
recall = memory.retrieve("继续上次的周报实验")
reader_context = recall.context
origin = recall.provenance
# 只有外部已确认采纳这个回答时才写入
if user_accepted:
    memory.accept(recall, event_id=receipt_id, reply=assistant_reply)
```

同一回执重放不增加次数。跨 run 提交、过期提交和拒答会被拒绝。历史回复作为带来源的待核实记录，只使用预算余量；不能插入完整记录就保留原证据。不会依据历史回复直接启动外部任务。生产中还应在写入前排除凭据及未经授权的内容。对照时指定 `mode="off"`、`"static"`、`"frequency"` 或 `"shuffled"`，默认只重排历史回复。该适配器要求用户明确采纳，和下面使用模拟反馈的冻结回放有区别。

## 公开题单上的受控比较

[MemoryBench-Full 固定版本](https://huggingface.co/datasets/THUIR/MemoryBench-Full/tree/ff445ac92148b04d6ba15f16a267239838de1ee8) 的 Big Bang 和 The Office 两组共 479 条训练记录、121 个测试 ID。保留完整官方划分。Friends 的训练折只用于开发，Friends 的测试题不计入本轮得分。早先已查看公开表结构与题面重叠情况。这里的留出是未用过测试判分的两部剧，不代表问题文字从未出现过。

[排序模块](../../associative_memory/trace_rank.py) 使用训练集中 5 种历史策略的首轮记录。每个请求只占一个时间步，同一请求的多份回复不能互相印证。通过原始检索编号、词项匹配与来源频率，把候选回复绑定到当时展示过的原文。取评分为 9 且通过统一非拒答筛选的记录建库，保留全量历史和原始时钟。Big Bang 有 396 个候选回复，The Office 有 278 个。模拟高分也可能对应无用回复。

静态对照已包含日期检索和完整候选回复库，按历史问题与回复相似度加权。动态方法在同一库中根据当前命中、其他请求的支持和反复共同出现的来源对增加分值。首五条原文始终保留。各组相同的 2,000 token 与 16,000 字节是上限，实际用量另计。每题另有一个不取历史回复的日期对照。算法读入训练交互和完整原始剧本，不能当作逐日时间截止或官方榜单复现。

- [冻结协议](../../runs/dialsim-trace-holdout-20261214/lock.json) 和 [离线检索核验](../../runs/dialsim-trace-holdout-20261214/verified.json) 包含 726 份检索输入。相同测试 ID 且完整输入相同，才在不同方法间复用一次贪心生成。每个 ID 都参与每组评分。
- 4B BF16 读者生成完成后再向远端提供参考答案。裁判是 27B BF16，分别用原提示和严格提示。保留首轮回复，缺失标签记错。[评分摘要](../../benchmarks/reproduction/experiments/dialsim-trace-holdout-20261214.json)记录了中断、输出封顶、批次调整和耗时。推理时间含暂停区间，不能直接拿来算硬件吞吐量。
- 主比较为 paired 减 static。按剧内相同问题正文聚类做一万次配对重采样。每种日期仍按行等权，附每题面等权结果。不同剧之间的独立性不能替代对更多应用的验证。
- 本地只读复核用 `python -B -m scripts.trace_holdout.verify` 和 `python -B -m scripts.trace_holdout.report`。需保留本地原始缓存和项目分词器。输出包括 [逐题 CSV](../../runs/dialsim-trace-holdout-20261214/rows.csv) 和 [两组判分不同的记录](../../runs/dialsim-trace-holdout-20261214/discordant.json)。

## 结果如何解释

完整动态方法按原提示从 49/121 到 54/121，严格复核从 44/121 到 49/121。净增加的 5 道题不等于提高 5 个百分点。主比较的 95% 区间覆盖零。117 个测试 ID 的问题正文曾出现在训练记录中。4 个未见正文样本在所有方法中均未答对。当前数据无法支撑新意图、任务执行和真实用户上的普遍收益。

[另一项任务接续评测](../workflow_trial/README.md)用公开交互语料模拟中断，首选工具的动态组未超过静态组。该结果和剧情问答不应混算。

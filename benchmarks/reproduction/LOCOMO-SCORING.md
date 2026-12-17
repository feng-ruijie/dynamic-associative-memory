# LoCoMo 这轮实验怎么判分

**12 月 13 日的 DeepSeek 三系统对照**使用统一语义正确率作为主指标，LoCoMo 原作者 F1 作为辅助指标。三家各答 96 题，首轮回答按固定种子匿名打乱，使用同一 DeepSeek Flash 判分。要求关键事实与必要列表项正确，接受等价的表述或日期，话题相近不能单独得分。[锁定的判分提示](../../runs/locomo-deepseek-96-20261212/judge/rubric.json) · [结果和异常](experiments/locomo-deepseek-flash-96-20261213.json)

以下说明 **12 月 12 日的 4B 对照**。当时比较 A-MEM 和 LightMem 的主指标为 A-MEM 作者的词集合 F1。两边都把回答和同一道题的参考答案交给同一份评分代码。每题先算 0 到 1 的分数，再对题目求平均并乘以 100。F1 为 29.76，表示平均每题得 0.2976 分。不能用这个数推算答对了几道题。

## 题目和分母

三段对话为 conv-26、conv-42、conv-49。每段每类选 8 题，共 120 题。LightMem 的 [LoCoMo 作者入口](https://github.com/zjunlp/LightMem/blob/80211869f55e9c2276a7e7f564356d6cb03b7d8c/experiments/locomo/search_locomo.py) 跳过第 5 类，因此两家主表都使用前四类的 96 题。本轮每类恰好等量，四类的平均值等于 96 题逐题平均值。

| 类别 | 考查内容 | 主表题数 | 全库题数 |
|---|---|---:|---:|
| 1 多跳 | 综合多条对话记录 | 24 | 282 |
| 2 时间 | 日期、相对时间和先后关系 | 24 | 321 |
| 3 开放域 | 结合对话和常识推断 | 24 | 96 |
| 4 单跳 | 直接查找一个事实 | 24 | 841 |
| 5 对抗 | 识别对话未提供的信息 | 0 | 446 |

第 5 类共选 24 题，A-MEM 额外报告含此类的 120 题 F1，以及单列的对抗题判对数。默认参考为 `Not mentioned in the conversation`。单列判对要求包含 `not mentioned` 或 `no information available`，并排除同时给出误导选项的情况。此处沿用固定版本的修正模式。参见 [A-MEM 评分器](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/utils.py) 和 [参考答案选择](https://github.com/WujiangXu/A-mem/blob/f9a173dec325d84fcc97e7828775c7b241c33466/load_dataset.py)。

## 同一份回答有三种读法

**1. A-MEM 作者 F1。** [评分代码](../../.local/baselines/amem/utils.py) 将文本转小写，把句号、逗号、叹号、问号换成空格，按空白切分并去重。设回答词集合为 P，参考词集合为 G，则单题 F1 为 `2 × |P ∩ G| ÷ (|P| + |G|)`。缺答或无重合得 0。多余词会降低精确率，缺少词会降低召回率。每个重合词等权，日期等价、同义词和否定关系不会自动识别。

**2. LoCoMo 原作者 F1。** [官方脚本](https://github.com/snap-research/locomo/blob/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/task_eval/evaluation.py) 去掉标点以及 a、an、the、and，提取英文词干，按词频计重合。第 1 类先按逗号拆分，对每个参考子答案选最匹配的预测子答案，再求平均。第 3 类只取参考答案第一个分号前的部分。第 2、4 类按完整短语判分。

**3. LightMem 作者的模型判分。** [裁判提示](https://github.com/zjunlp/LightMem/blob/80211869f55e9c2276a7e7f564356d6cb03b7d8c/experiments/locomo/llm_judge.py) 将题目、参考答案和预测交给模型，要求作出二选一判断。回答较长、措辞不同，或日期写法不同，仍可能判对。提示允许较宽松的主题匹配。本轮按用户指定用同一个 4B 模型自评，属于补充诊断，不能视为人工复核或独立模型裁判。

## 用本轮的实际回答试算

| 参考答案 | 首轮预测 | A-MEM F1 × 100 | LoCoMo F1 × 100 | 4B 自评 |
|---|---|---:|---:|---|
| Adoption agencies | Caroline researched adoption agencies. | 66.67 | 66.67 | 对 |
| July 2023 | This month (July 2023). | 0 | 66.67 | 对 |
| Swimming | Evan is doing low-impact exercises. | 0 | 0 | 错 |

第一题命中 2 个词，预测有 4 个不同词，参考有 2 个，计算为 `2 × 2 ÷ (4 + 2)`。第二题的括号被 A-MEM 保留下来，`(july` 和 `2023)` 都没有命中。第三题在检索第 11 条已经提到游泳，回答遗漏了具体运动。

## 指标边界

LightMem 同一批 96 份回答对应的 A-MEM F1 为 **29.76**，LoCoMo F1 为 **31.19**，4B 自评判对 **61/96（63.54%）**。全库非对抗题中单跳题占 54.61%，本组仅占 25%。按全库占比重加权可用于解释样本差异，不能当成跑完全库后的成绩。

证据召回独立计算。91 题有可直接匹配原发言编号的非空证据标注，每题取命中的标注编号数除以该题标注编号总数，再求平均。未纳入这项诊断的 5 题仍参与回答判分。来源编号命中不保证提取文本保留了所需事实。

原始回复无论正确、错误、拒答或触顶，都保留首轮文本，使用作者解析和异常处理逻辑。重试诊断与正式结果分开记录。详见[逐题评分](../../runs/locomo-4b-official-20261212/first/diagnostic-with-judge/review.json)、[题单](../../runs/locomo-4b-official-20261212/cohort.json)和[分数复核摘要](experiments/locomo-lightmem-score-audit-20261212.json)。

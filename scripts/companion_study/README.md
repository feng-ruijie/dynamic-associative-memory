# 从共同修改记录找回配套材料

这里用公开项目历史检验一个具体问题。给定正在改动的一个文件，在它被修改以前的历史中能否找回相关的其他文件？数据是代理信号。没有跟着改动，不能说明该文件没有帮助。

## 可用接口

[CompanionMemory](../../associative_memory/companion_memory.py) 维护一个项目的有序历史。每个用户和项目用单独实例。只喂入实际采纳并已经发生的变动。路径作为字符串处理，接口不会打开、修改文件或发起外部请求。

```python
from associative_memory.companion_memory import CompanionMemory

memory = CompanionMemory()
for event in accepted_changes:
    memory.observe(event.id, day=event.utc_day, paths=event.changed, deleted=event.deleted)

result = memory.suggest(active_path, limit=3)
for suggestion in result.suggestions:
    print(suggestion.item, suggestion.score)
    print(suggestion.direct_uses, suggestion.nearby_uses)
```

`utc_day` 用整数日期序号。历史顺序以传入的事件顺序为准。相同回执重复投递幂等，同一 ID 的内容冲突会报错。删除的对象不沿用先前的直接关联。重新调用 `suggest` 不会强化它自己的答案。候选分数只用于排序。返回的历史例子便于核查，不能据它们确定模型内部的因果贡献。

默认保留最近 512 个事件位置，超过 30 条非删除项的大批变动不建立共同使用边。未达到 200 个历史事件或活动文件不足 10 个时返回 `warmup`。已知路径使用历史配对与同目录线索。未知路径使用相似文件激活间接联系。未知路径模型只在真正新增的路径上验证过，旧文件重新进入窗口时需要单独验证。

## 数据边界

所有采集均为公开仓库 Git 的部分裸克隆，未检出或执行源码。按默认分支第一父链取最多 1,400 次变化，另取一条边界记录。合并提交与第一父项比较。关闭重命名识别，因此部分新增记录可能是更名。仅将路径、变化类型、提交哈希、时间用于建立可复查的轨迹。作者和提交消息不作为特征。评测端只用提交哈希给本次揭示的线索做确定性抽样。模型看不到其他当次变化。时间戳只用于已知历史的按日统计。

| 数据组 | 项目数量 | 任务 |
|---|---:|---|
| [初始数据](../../runs/companion-history-20261215) | 40 | 10 个训练、6 个验证、24 个测试 |
| [追加数据](../../runs/companion-novelty-20261215) | 28 | 新项目验证同目录迁移和新配对提升，沿用最初 10 个训练项目 |
| [新增文件](../../runs/companion-discovery-20261215) | 24 | 使用前述 10 加 28 个项目重新拟合新增文件模型，6 个验证项目保持不变，24 个项目单独测试 |

每组的 `source/*.json` 记录远程 URL、HEAD、最早边界、提交数量和回放文件散列。`source/*.jsonl` 是实际使用的首父链顺序，删除 `.local/datasets/change-prefixes-20261215` 下的本地裸仓库不影响已有离线评分，但会失去原始版本树。所有仓库均保留发布者的权利，勿直接分发缓存。

**分母。** 主指标要求至少一条同次改动的配套文件已出现在当前窗口。按项目先算各自命中率，再等权平均。各报告同时给出合并命中数、包含未知对象的辅助结果、候选池上限和按项目配对的区间。三批任务分母不同，不能做直接总分排名。候选最多 72 项，最后展示 3 项。新增文件实验中，候选池覆盖与同池排序分开评估。

**4B 复核。** 在已评分的项目里按提交哈希抽取子样本，给模型匿名表格。已知文件最多 15 个候选，新增文件最多 12 个。只提供字母代号、角色和数值特征，没有路径原文、代码或提交消息。所有方法沿用同一顺序。三项编号重复或 JSON 不合规一律计错。

## 查看与离线核验

先读[总报告](../../benchmarks/reproduction/experiments/association-study-20261215.md)和[结果索引](../../benchmarks/reproduction/current-results.json)。在仓库根目录运行下列命令即可读取原有结果，不会启动 GPU 或重新下载数据。

```text
python -B -m scripts.current_results --verify
python -B -m scripts.companion_study.score
python -B -m scripts.companion_study.peer_score
python -B -m scripts.companion_study.cold_score
python -B -m scripts.companion_study.reader_score
python -B -m scripts.companion_study.cold_grade
python -B -m scripts.companion_study.strength_score
```

在 Windows 上按项目约定使用 Python 3.13 的绝对路径。生成、拟合、远端推理和数据下载脚本为复现实验提供源码，新的独立试验需要不同的输出目录和未开分的项目。部署接口只依赖 NumPy 及[封存参数](../../configs/companion-memory.json)。训练和部分审计脚本另依赖 scikit-learn、PyArrow 和 threadpoolctl。

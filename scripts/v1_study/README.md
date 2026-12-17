# AgentOS 动态关联 V1 复核

所有操作从仓库根目录运行，使用 Python 3.11 或更高版本，保留断言。名称带日期的目录是历史记录，不要用新实验覆盖。用户只想查看成绩时，第一条命令即可。

## 离线核验

```powershell
python -B -m scripts.current_results --verify
python -B -m unittest discover -s tests
python -B -m scripts.v1_study.score_plans output/v1/benchmark/answers.jsonl runs/agent-memory-v1-20261215/benchmark/v1.jsonl
```

[研究报告](../../output/v1/report.md) 和 [发布包接入](../../agentos_memory/README.md) 使用不同的入口。研究成绩来自 [冻结协议](../../runs/agent-memory-v1-20261215/protocol.json) 和 [冻结决策实现](../../associative_memory/v1/)。`agentos_memory` 额外检查真实输入中的引语和否定。正式运行 4B 与向量服务的宿主需要自行提供模型回调。离线演示不请求 API。

## 复算已经保存的结果

[原始目录](../../runs/agent-memory-v1-20261215/) 含完整题面、逐条输出、生成 ID、锁文件与环境摘要。需要 NumPy。重算已经存在的结果时，决策、分数与哈希必须一致，历史时间测量值保留。独立判分器只用标准库。

```powershell
python -B -m scripts.v1_study.native independent
python -B -m scripts.v1_study.contrast
python -B -m scripts.v1_study.behavior
python -B -m scripts.v1_study.lm_audit lm-dev lm-cover-dev lightmem lightmem-covered
python -B -m scripts.v1_study.external
python -B -m scripts.v1_study.contrast --matched
python -B -m scripts.v1_study.evidence_audit
python -B -m scripts.v1_study.tails
python -B -m scripts.v1_study.account
python -B -m scripts.v1_study.checkpoints --final
python -B -m scripts.v1_study.comparison
python -B -m scripts.v1_study.diagnostics
python -B -m scripts.v1_study.external_plot
python -B -m scripts.v1_study.paper
```

- 逐题计划与状态见 `independent/native/details.json`。提示、输入输出 token、首轮输出与结束原因见 `independent-front`。独立题面是 `independent/prefixes.json`，其中保留了偏好真值用于诊断，**不得直接发给参评系统**。对外使用 [observations.jsonl](../../output/v1/benchmark/observations.jsonl)，授权客户端提供已确认的任务及回执。
- LightMem 两组各有一个 `archived.tar.gz`。内部按 20 段历史一组，plan 保存分段和抽取请求，pre 和 post 保存处理前后条目、材料、查询和向量检索结果。extract、update 的逐批 JSON 行保存首轮原文与生成时间。补齐分段组的 extra 只保存新生成，其他记录通过同组同阶段的 reused_keys 引用原始回应。
- `matched/jobs.json` 是 4B 真正看到的全部请求。packing 逐条记录送入的证据和超预算跳过数，evidence 将匿名 job 关联到方法与题号。读取器没有拿到答案文件。原始回执在 raw.jsonl，答案选择与完整计划在 details.json。
- [同题对照页](../../output/v1/comparison.html) 可在本机离线查看每道题的原始证据、选项、首轮回复和分类。comparison 用独立解析器重新核对全部 4,800 份原答。evidence_audit 从实际请求中剥离选项和问题，仅在证据正文中检查编号是否可见。浏览器复核命令为 `node scripts/v1_study/check_comparison.cjs`。
- 公开仓库使用 `public/registered.json` 中预先固定的 24 项清单。获取回执在 attempt-0 和 attempt-1 中。首次 rails/rails 传输失败，保留首轮历史后补采。source 只含提交路径变更元数据。复算结果用 `python -B -m scripts.v1_study.public_score`，需先有按本地与远端分别保存的两份数值推理文件。上游头文件和配置均有哈希。
- 旧的 1,152 个补充响应保存在 continuation。续收前缀与旧文件必须逐字节一致。意图开发、回归、变体分别在 intent-dev、intent-regression、intent-transfer。开发前的实现副本仅保存在 calibration/prior。不要重跑旧题后挑选结果。

## 独立复现实验时的顺序

这些步骤描述原实验的输入输出关系。新实验需要独立目录、重新冻结清单、保存实际环境与耗时，不能与本轮混写。当前脚本默认拒绝覆盖不同内容或已完成的任务。

1. 在开发项目上确定配置，冻结 `freeze.py` 的模块和摘要后，`independent.py` 生成新项目。在本地保管全部答案。每段历史与每个题目用唯一键连接，所有可见时间严格早于请求。
2. `frontend.py` 构造意图和偏好任务，`embedding.py` 构造去重文本的编码请求。仅将模型输入、配置锁和推理入口送往预置模型的机器。生成入口是 `scripts/return_study/reader.py`，编码入口为 `vectors.py`。工作机从 `.local/scnet_models` 离线加载模型。回答不重试，未返回结果的显存错误才可以拆批。取回回执、退出码与日志再运行 native。
3. `diary.prepare_light` 将同一历史映射到逐日记录。`light.py` 使用固定上游提交、`lm_probe.py` 中的离线依赖路径、前一轮归档的 `light_transport.py` 和 `batch.py`。原分段正常完成后单独调用 `light_complete.py`，仅将末轮两次分段结果合并。两组审计均验证首轮输出、消息哈希、日记来源和入库记录。
4. `external --build` 只在新的完整写入归档上使用。固定本地 tokenizers 词表，为所有方法构造相同选项、系统提示和当前请求。选择题共 4,800 次。上传读取器、jobs 和 lock，响应与旧题答案隔离。完成后运行 external 无参计分。禁止向读取器发送 evidence、options 或隐藏答案文件。
5. `figures`、`external_plot`、`paper` 负责统计图和报告。需要 Matplotlib 及中文字体，默认读取微软雅黑，可用 AGENTOS_CJK_FONT 指定本地文件。`package` 在临时目录离线构建 wheel 并验证安装。浏览器检查使用本地 Chrome 和 playwright-core。最终归档校验会锁定版本，修改实现或对照应使用新的发布目录。

## 判分和开销

精确判定比较动作、任务及必要参数。选项读取另以“任务或全部材料是否选对”为主指标。按 50 个项目做配对区间，不能把同项目的两类历史和六个请求当作独立参与者。其余消融、代价比和干预检查都不能替代主比较。

用量表按 4B 实际生成的输入和输出分别统计，排除左侧填充，包含正常生成的结束标记。只算本轮新生成。各系统的等效成本则包含复用的公共组件，禁止将等效成本行再次相加。MiniLM 与 LLMLingua 的编码 token 未独立测量，向量编码与压缩阶段耗时见各自回执。

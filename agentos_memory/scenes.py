"""Small, invented histories for an executable demo. No evaluated case or label is loaded."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from itertools import product
from typing import NamedTuple

from . import AgentMemory, Request

DAY = 86_400_000
EPOCH = datetime(2026, 4, 1, 9, tzinfo=timezone(timedelta(hours=8)))
PROJECT = "memory-lab"
TITLE = {"test": "动态记忆评测", "cache": "缓存性能测试", "train": "检索训练",
         "chain": "评测报告", "other": "对照实验"}
QUESTIONS = ("再帮我跑一轮", "再跑一次，这次换成 9B，并发 4", "看下现在的进度", "上次为什么失败？",
             "先别重跑", "再跑一次缓存性能测试")
CONTEXT = ("检索", "推理")
SCENES = ("pair", "trial", "chain", "file")
CHECKS = {
    "pair": ((1, "首次使用"), (5, "多次采纳"), (14, "隔周回来"), (97, "90 天后")),
    "trial": ((4, "原有习惯"), (7, "三天试用中"), (12, "试用已到期"), (15, "确认新习惯")),
    "chain": ((2, "第一次联用"), (5, "形成路径"), (15, "跨周接续"), (32, "材料已撤回")),
    "file": ((1, "近期提交"), (4, "多次合改"), (7, "出现新文件"), (15, "一周以后")),
}


class Demo(NamedTuple):
    scene: str = "pair"
    step: int = 2
    reverse: bool = False
    tag: int = 0
    text: str = QUESTIONS[0]


def make(inputs):
    if type(inputs) is not dict or inputs.keys() - set(Demo._fields):
        raise ValueError("无效的场景请求")
    d = Demo(**inputs)
    if (d.scene not in SCENES or type(d.step) is not int or not 0 <= d.step < 4
            or type(d.tag) is not int or d.tag not in (0, 1) or type(d.reverse) is not bool
            or not isinstance(d.text, str) or len(d.text) > 512):
        raise ValueError("请检查场景、时间点和输入长度")
    return d


def tick(day):
    return int(EPOCH.timestamp() * 1000) + day * DAY


def date(stamp):
    return datetime.fromtimestamp(stamp / 1000, EPOCH.tzinfo).strftime("%m.%d")


def history(d):
    events, captions = [], {}

    def add(day, label, kind, **fields):
        eid = f"E{len(events) + 1:02d}"
        events.append(dict(project=PROJECT, id=eid, time=tick(day) + len(events), kind=kind, **fields))
        captions[eid] = label

    def task(name, roles=()):
        add(0, "登记任务 · " + TITLE[name], "register", task=name, tool="evaluate" if not roles else "compile",
            title=TITLE[name], config={"model": "4B", "workers": 2}, roles=list(roles))

    def used(day, name, context, once=False):
        add(day, f"{context} · {TITLE[name]}" + ("（仅这次）" if once else ""), "choice",
            view="实验台", context=context, task=name, accepted=True, once=once)

    if d.scene == "pair":
        task("test")
        task("cache")
        task("train")
        a, b = ("cache", "test") if d.reverse else ("test", "cache")
        for i in (1, 2, 4, 6):
            used(i, a, CONTEXT[0])
            used(i, b, CONTEXT[1])
        used(7, "train", CONTEXT[0], once=True)
        add(7, "缓存性能测试 · 最近一次失败", "run", task="cache", run_id="latency-07",
            status="failed", error="等待缓存就绪超时")
    elif d.scene == "trial":
        task("test")
        task("train")
        for i in (1, 2, 3, 4):
            used(i, "test", CONTEXT[0])
        add(6, "仅在实验台试用检索训练 3 天", "scope", task="train", scope="page",
            op="window", days=3, view="实验台")
        for i in (6, 7, 8, 13, 14):
            used(i, "train", CONTEXT[0])
    elif d.scene == "chain":
        task("chain", ["script", "source", "preset"])
        resources = [("script", "report", "report.py"), ("source", "eval", "memory.jsonl"),
                     ("preset", "std", "standard.yml"), ("source", "temp", "sample.jsonl"),
                     ("preset", "dev", "debug.yml")]
        values = {key: value for _, key, value in resources}
        values["chain"] = TITLE["chain"]
        for role, ref, value in resources:
            add(0, "登记材料 · " + value, "resource", role=role, ref=ref, value=value)
        for day in (1, 3, 5):
            for left, right in (("chain", "report"), ("report", "eval"), ("eval", "std")):
                add(day, values[left] + " → " + values[right], "link",
                    source=left, destination=right, accepted=True)
        add(6, "report.py → sample.jsonl（仅这次）", "link", source="report",
            destination="temp", accepted=True, once=True)
        add(31, "撤回 · memory.jsonl", "retire", ref="eval")
    else:
        # A real warm-up prefix for CompanionMemory, kept out of the compact visible list.
        for i in range(208):
            module = ("load", "cache", "query", "rank", "export", "filter", "cost", "index")[i % 8]
            paths = [f"src/{module}.py", f"tests/test_{module}.py"]
            if i % 5 == 0:
                paths.append("docs/reference.md")
            add(i // 2 - 104, "  +  ".join(paths), "files", paths=paths, accepted=True)
        for day, paths in (
            (1, ["src/query.py", "tests/test_query.py", "docs/query.md"]),
            (2, ["src/rank.py", "tests/test_rank.py", "docs/query.md"]),
            (3, ["src/query.py", "tests/test_query.py"]),
            (4, ["src/rank.py", "tests/test_rank.py", "tests/test_query.py"]),
            (5, ["src/cost.py", "tests/test_cost.py"]),
            (6, ["src/query.py", "tests/test_query.py", "docs/query.md"]),
            (7, ["src/query_async.py"]),
        ):
            add(day, "  +  ".join(paths), "files", paths=paths, accepted=True)
    return events, captions


def replay(d):
    """Replay the observed prefix once. Future records are never passed to the ranker."""
    day = CHECKS[d.scene][d.step][0]
    now = tick(day) + DAY // 3
    events, captions = history(d)
    prefix = [r for r in events if r["time"] < now]
    timeline = [dict(id=e["id"], date=date(e["time"]), kind=e["kind"],
                     label=captions[e["id"]], context=e.get("context")) for e in prefix if e["time"] >= tick(0)]
    tag = CONTEXT[d.tag if d.scene == "pair" else 0]
    result = dict(timeline=timeline, date=date(now), tag=tag)
    with AgentMemory(":memory:", "demo", offset_minutes=480) as agent:
        agent.record_batch(prefix)
        if d.scene == "file":
            seed = "src/query.py" if d.tag else "src/query_async.py"
            prediction = agent.companions(PROJECT, before=now, seed=seed)
            result.update(seed=seed, files=asdict(prediction))
        else:
            request = Request(PROJECT, now, text=d.text, view="实验台", context=tag)
            plans = agent.compare(request, policies=("v1", "latest", "count", "decay", "no_link"))
            result["plans"] = {k: v.to_dict() for k, v in plans.items()}
    return result


def cases():
    for scene in SCENES:
        variants = (False, True) if scene == "pair" else (False,)
        tags = (0, 1) if scene in ("pair", "file") else (0,)
        prompts = range(1) if scene == "file" else range(len(QUESTIONS))
        for step, flip, tag, p in product(range(4), variants, tags, prompts):
            d = Demo(scene, step, flip, tag, QUESTIONS[p])
            yield f"{scene}/{step}/{int(flip)}/{tag}/{p}", replay(d)


def metadata():
    return dict(tasks=TITLE, checkpoints=CHECKS, prompts=QUESTIONS, contexts=CONTEXT)

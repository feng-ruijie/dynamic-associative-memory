"""Regression and isolation checks for the user-facing package."""
from __future__ import annotations

from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agentos_memory import (AgentMemory, Dense, Intent, Request, Settings, model_classifier,
                            normalized_plan, preference_fields)
from agentos_memory.__main__ import stream
from agentos_memory.scenes import CHECKS, DAY, Demo, QUESTIONS, make, replay


def register(task="main", project="team", time=0):
    return dict(kind="register", task=task, id="reg-" + task, time=time, project=project,
                config={"model": "4B", "workers": 2}, tool="bench")


def request(t=1000, text="再跑一次", **options):
    return Request("team", t, text, **options)


class Isolated(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "agent.db"
        self.m = AgentMemory(self.db, "owner")
        self.addCleanup(self.m.close)
        self.m.record(register())

    def add(self, kind, n, **kwargs):
        return self.m.remember("team", id=str(n), time=n, kind=kind, **kwargs)

    def test_idempotent_reopen(self):
        with AgentMemory(self.db, "owner") as peer:
            self.assertFalse(peer.record(register()))
            self.assertEqual(peer.suggest(request()).task, "main")
            with self.assertRaises(ValueError):
                peer.record({**register(), "tool": "different"})
            self.assertEqual(self.m.history("team"), [register()])

    def test_rollback_across_projects(self):
        with self.assertRaises(ValueError):
            self.m.record_batch([register("extra"), register(project="new"), register("main", time=4)])
        self.assertEqual(self.m.history("team"), [register()])
        self.assertFalse(self.m.history("new"))

    def test_owner_and_project_isolation(self):
        with AgentMemory(self.db, "elsewhere") as other:
            self.assertEqual(other.history("team"), [])
            self.assertEqual(other.suggest(request()).reason, "no_tasks")
            self.assertTrue(other.record(register("other")))
            self.assertEqual(other.suggest(request()).task, "other")
        self.assertEqual(self.m.suggest(request()).task, "main")
        self.assertEqual(self.m.suggest(Request("elsewhere", 1000, "再跑一次")).action, "clarify")

    def test_strict_cutoff(self):
        self.assertEqual(self.m.suggest(request(0)).reason, "no_tasks")
        original = self.m.suggest(request(1))
        self.add("set_default", 1, task="main", patch={"workers": 7})
        self.assertEqual(self.m.suggest(request(1)), original)
        self.assertEqual(self.m.suggest(request(2)).plan["arguments"]["workers"], 7)
        with self.assertRaises(ValueError):
            self.m.record(register("stale"))

    def test_unknown_and_non_json(self):
        for bad in [dict(config={"b": float("nan")}), dict(config={1: 3}),
                    dict(config={"b": (1,)}), dict(time=True), dict(kind="execute"), dict(id="")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.m.record({**register("another"), **bad})

    def test_read_only_and_detached(self):
        values = self.m.compare(request())
        values["v1"].plan["arguments"]["workers"] = 123
        self.assertEqual(values["decay"].plan["arguments"]["workers"], 2)
        self.assertEqual(self.m.suggest(request()).plan["arguments"]["workers"], 2)
        self.assertEqual(len(self.m.history("team")), 1)

    def test_failure_lifecycle(self):
        self.add("run", 1, task="main", run_id="r1", status="running", once=True)
        self.assertEqual(self.m.suggest(request()).action, "check")
        with self.assertRaises(ValueError):
            self.add("finish", 2, task="main", run_id="unknown", status="ok")
        self.add("finish", 2, task="main", run_id="r1", status="failed", error="E_TIMEOUT")
        self.assertEqual(self.m.suggest(request()).action, "inspect")
        self.assertEqual(self.m.suggest(request(text="查进度")).plan["status"], "failed")
        with self.assertRaises(ValueError):
            self.add("repair", 3, task="main", run_id="r0", patch={})
        self.add("repair", 3, task="main", run_id="r1", patch={"workers": 1})
        self.assertEqual(self.m.suggest(request()).plan["arguments"]["workers"], 1)
        self.assertEqual(self.m.suggest(request(text="上次为什么失败？")).plan["run_id"], "r1")
        self.add("run", 4, task="main", run_id="r2", status="running", once=True)
        self.add("finish", 5, task="main", run_id="r2", status="ok", accepted=True)
        self.assertEqual(self.m.snapshot("team", before=6).uses, [])

    def test_only_accepted_success(self):
        with self.assertRaises(ValueError):
            self.add("run", 3, task="main", run_id="r", status="failed", accepted=True, error="oops")
        self.add("choice", 4, task="main", accepted=False)
        self.add("choice", 5, task="main", accepted=True, once=True)
        self.add("run", 6, task="main", run_id="r", status="ok", accepted=True)
        self.assertEqual([r["id"] for r in self.m.snapshot("team", before=7).uses], ["6"])

    def test_overrides_stay_local(self):
        prompt = request(text="按惯例再跑一轮，这次模型换成9B，并发四")
        proposal = self.m.suggest(prompt)
        self.assertEqual(proposal.plan["arguments"], {"model":"9B", "workers":4})
        self.assertEqual(self.m.suggest(request()).plan["arguments"], register()["config"])
        self.assertNotIn("output", normalized_plan(proposal.plan))

    def test_unresolved_parameters(self):
        for text in ["再跑一次，换个模型", "再跑，并发 0", "再跑，并发 2，并发 6", "再来一次，批量 2",
                     "以后默认改成并发三，再跑一次"]:
            with self.subTest(text=text):
                self.assertEqual(self.m.suggest(request(text=text)).action, "clarify")
        self.assertEqual(self.m.suggest(request(override={"workers": True})).action, "clarify")

    def test_facts_are_versioned(self):
        self.add("fact", 7, ref="platform", text="部署方式是本地容器")
        self.add("fact", 9, ref="platform", text="部署方式是云主机")
        self.add("forget", 10, ref="platform")
        self.assertEqual(self.m.recall("team", before=9, text="部署")[0]["event"], "7")
        self.assertEqual(self.m.recall("team", before=10, text="部署")[0]["event"], "9")
        self.assertFalse(self.m.recall("team", before=11, text="部署"))

    def test_pin_and_cancel(self):
        self.m.record(register("alt"))
        self.add("pin_next", 12, task="alt")
        self.assertEqual(self.m.suggest(request()).task, "alt")
        self.assertEqual(self.m.suggest(request(task="main")).task, "main")
        self.add("choice", 13, task="alt", consumes_next=True, accepted=True)
        self.assertIsNone(self.m.snapshot("team", before=14).pin)
        self.add("cancel", 15, task="alt")
        self.assertEqual(self.m.suggest(request(task="alt")).action, "clarify")
        self.assertEqual(self.m.suggest(request()).task, "main")

    def test_rule_expiry_is_local_calendar(self):
        self.m.record(register("other"))
        self.add("scope", 1, op="set", scope="project", task="main")
        self.add("scope", 2, op="window", scope="page", days=1, task="other", view="page")
        with AgentMemory(self.db, "owner", offset_minutes=480) as local:
            boundary = DAY * 2 // 3
            self.assertEqual(local.suggest(request(boundary - 1, view="page")).task, "other")
            self.assertEqual(local.suggest(request(boundary, view="page")).task, "main")
            self.assertEqual(local.suggest(request(3, view="another")).task, "main")

    def test_missing_classifier_output(self):
        for raw, eos in [('{"action":"repeat"}',False), ('{"action":"repeat","x":1}',True),
                         ('{"action":"status","action":"repeat"}',True), ("R",True)]:
            reader = model_classifier(lambda text: (raw,eos))
            self.assertEqual(reader("please").action, "clarify")

    def test_negative_and_quoted_inputs(self):
        for text in ["“再跑一轮”怎么翻译？", "先不要重做", "如果再做一次会怎样", "不要再跑一次",
                     "暂停重试", "They said “run it again”", "Leave the task alone, never retry it",
                     "Do not resume the job", "Please repeat or check the status", "取消并重新跑"]:
            with self.subTest(text=text):
                self.assertEqual(self.m.suggest(request(text=text)).action, "clarify")
        self.assertEqual(self.m.suggest(request(text="先不要重跑，只看进度")).action, "status")
        self.assertEqual(self.m.suggest(request(text="Do not retry, just check progress")).action, "status")

    def test_restrict_model_once_per_request(self):
        calls = []
        def reply(s):
            calls.append(s)
            return '{"action":"repeat"}', True
        with AgentMemory(self.db,"owner",classifier=model_classifier(reply)) as m:
            self.assertEqual(m.compare(request())["v1"].action, "propose")
            self.assertEqual(m.suggest(request(text="Stop the job, then retry")).action,"clarify")
            self.assertEqual(m.resolve_choice(request(text="不要重跑"),task="main").action,"clarify")
            self.assertEqual(m.suggest(request(text="job",intent=Intent("status"))).action,"status")
            self.assertEqual(len(calls),1)

    def test_quoted_vs_possessive_and_ellipsis(self):
        for text in ["Let’s run it again", "请按之前的安排，还是继续执行", "Retry Monday’s backup"]:
            self.assertEqual(self.m.suggest(request(text=text)).action, "propose")
        for text in ["He wrote ‘retry’ last week", "查进度还是重跑？", "再跑一轮还是看看报错？"]:
            self.assertEqual(self.m.suggest(request(text=text)).action, "clarify")
        self.add("run", 15, task="main",run_id="rid",status="failed",error="timeout")
        self.assertEqual(self.m.suggest(request(text="先别重试，看下报错的根因")).action, "inspect")

    def test_activity_feed(self):
        q = request(channel="desktop")
        with self.assertRaises(ValueError):
            self.m.forecast_activity(q)
        self.m.record(register("other"))
        self.add("choice",1,task="main",channel="desktop",accepted=True)
        self.add("complete_visit",2,visit="1")
        self.add("choice",3,task="other",channel="desktop",accepted=True)
        for option in (False,True):
            with AgentMemory(self.db, "owner", completion_feed=option) as memory:
                ranking=memory.forecast_activity(q)
                self.assertEqual(ranking.method,"response" if option else "full")
        with self.assertRaises(ValueError):
            self.add("complete_visit",4,visit="1")

    def test_record_reader_json_lines(self):
        src = StringIO('invalid\n{"op":"invalid"}\n{"op":"suggest","request":{"project":"team",'
                       '"time":2,"text":"再帮我跑一轮"}}\n')
        output=StringIO()
        stream(self.m,src,output)
        self.assertEqual([json.loads(x)["ok"] for x in output.getvalue().splitlines()], [False,False,True])


class Scenarios(unittest.TestCase):
    def test_preference_protocol(self):
        self.assertEqual(preference_fields("在这页试三天",lambda _:("L3",True)),
                         {"op":"window","scope":"page","days":3})
        for raw, end in (("L3",False),("L-1",True),("N or L3",True),("G0",True)):
            self.assertEqual(preference_fields("设置",lambda _:(raw,end))["op"],"invalid")

    def test_change_only_pairing(self):
        left=replay(Demo())["plans"]["v1"]
        right=replay(Demo(reverse=True))["plans"]["v1"]
        self.assertEqual(left["plan"]["task"],"test")
        self.assertEqual(right["plan"]["task"],"cache")
        self.assertEqual(right["plan"]["action"],"inspect")
        self.assertEqual(replay(Demo(step=0))["plans"]["v1"]["reason"],"sparse_history")

    def test_temporary_free_choice(self):
        views=[replay(Demo("trial",n))["plans"]["v1"] for n in range(4)]
        self.assertEqual([v["plan"].get("task") for v in views],["test","train",None,"train"])
        self.assertEqual(views[2]["reason"],"confirm_after_trial")
        self.assertEqual(len(views[3]["diagnostics"]["reinstated"]),3)

    def test_retracted_material(self):
        result=replay(Demo("chain",2))["plans"]["v1"]
        self.assertEqual(result["materials"],{"script":"report","source":"eval","preset":"std"})
        for i in (0,3):
            self.assertEqual(replay(Demo("chain",i))["plans"]["v1"]["reason"],"unresolved_role")

    def test_new_artifact_uses_witnesses(self):
        files=replay(Demo("file",1))["files"]
        self.assertEqual(files["method"],"new")
        self.assertFalse(files["suggestions"][0]["direct_uses"])
        self.assertTrue(files["suggestions"][0]["nearby_uses"])

    def test_bad_scene_requests(self):
        for msg in ({"tag":True},{"step":-1},{"scene":"bad"},{"text":None},{"db":"x"}):
            with self.assertRaises(ValueError):
                make(msg)

    def test_dense_contract(self):
        self.assertAlmostEqual(Dense(lambda seq:[[1,0] for _ in seq]).scores("q",["a"])[0],1.)
        with self.assertRaises(ValueError):
            Dense(lambda seq:[[1,0]]).scores("q",["a"])
        with self.assertRaises(ValueError):
            Settings(retention=0)

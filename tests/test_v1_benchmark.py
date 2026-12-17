"""Protocol invariants; no model, service, or held-out answer file is needed."""
import unittest
from unittest.mock import patch

from scripts.v1_study import diary, measures, recall, score_plans
from scripts.v1_study.external import answer
from scripts.v1_study.common import DAY


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id":"q", "cluster":0, "kind":"weak", "language":"zh",
                    "days":30, "distribution":"regular",
                    "plan":{"action":"propose","task":"x","tool":"runner","arguments":{"workers":1}}}

    def evaluate(self, plan):
        summary, rows = score_plans.evaluate([self.row],[dict(id="q",plan=plan)])
        return rows[0]

    def test_missing_never_removed(self):
        summary, rows = score_plans.evaluate([self.row],[])
        self.assertEqual(summary["sections"]["overall"]["n"],1)
        self.assertEqual(rows[0]["loss"],5)
        self.assertEqual(rows[0]["missing"],1)

    def test_strict_parameter_types(self):
        self.assertFalse(measures.strict(1,True))
        self.assertFalse(measures.strict({"n":[1]}, {"n":[1.0]}))
        for bad in (True, 1.0, "1", None):
            plan={**self.row["plan"],"arguments":{"workers":bad}}
            self.assertEqual(self.evaluate(plan)["wrong"],1)
        self.assertEqual(self.evaluate({**self.row["plan"],"output":"fresh"})["correct"],1)
        self.assertEqual(self.evaluate({"action":"clarify"})["extra"],1)

    def test_invalid_does_not_get_clarification_credit(self):
        plan=dict(action="clarify")
        summary, rows=score_plans.evaluate([{**self.row,"plan":plan}],
                                  [dict(id="q",plan=plan,invalid=True)])
        self.assertEqual(rows[0]["correct"],0)
        self.assertEqual(rows[0]["wrong"],1)

    def test_duplicate_and_unknown_ids(self):
        with self.assertRaises(ValueError):
            score_plans.evaluate([self.row],[{"id":"unknown","plan":None}])
        with self.assertRaises(ValueError):
            score_plans.evaluate([self.row],[{"id":"q","plan":None}]*2)

    def test_external_strict_selection(self):
        table={"A":dict(task="x",materials={}),"Q":dict(task=None,materials={})}
        for text in ('{"pick":"A","pick":"Q"}', "A", '{"pick":"X"}', '{"pick":["A"]}',
                     '{"pick":"Q","why":"evidence"}'):
            self.assertIsNone(answer(dict(output=text,finish="eos"),table))
        self.assertIsNone(answer(dict(output='{"pick":"A"}',finish="length"),table))
        self.assertEqual(answer(dict(output='{"pick":"Q"}',finish="eos"),table),table["Q"])

    def test_whole_evidence_only_within_budget(self):
        rows=[dict(id=i,text=f"2025-01-{i+1:02d} "+("x"*1600 if not i else "ok")) for i in range(15)]
        with patch.object(recall,"length",len):
            short=recall.pack(rows,bounded=True)
            self.assertNotIn(0,short["ids"])
            self.assertEqual(short["skipped"],1)
            self.assertEqual(short["ids"],list(range(1,12)))
            self.assertNotIn("xxx",short["body"])
            self.assertEqual(recall.pack(rows,bounded=False)["n"],15)

    def test_case_id_is_not_used_for_options(self):
        q=dict(project="p",view="v",context="a",text="再跑一轮",task=None)
        data=[dict(kind="register",task=x) for x in ["pp","qq","rr"]]
        self.assertEqual(recall.options(dict(events=data,id="x"),dict(q,id="1")),
                         recall.options(dict(events=data,id="y"),dict(q,id="2")))

    def test_inferred_effect_absent_from_diary(self):
        event=dict(time=DAY,id="r1",kind="scope",op="set",scope="page",view="v",task="t",text="any")
        def render(x):
            return diary.history(dict(lang="zh",events=[x]))
        self.assertEqual(render(event),render(dict(event,scope="project",op="window",days=8)))
        self.assertEqual(render(event)[0]["ids"],["r1"])

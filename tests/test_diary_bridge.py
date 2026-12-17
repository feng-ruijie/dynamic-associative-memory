"""Bilingual journal import contract. All examples here are invented for these tests."""
import unittest

from agentos_memory import AgentMemory, Request
from agentos_memory.diary import DiaryError, Entry, import_diary, parse_diary

TASK='register task-a Quarterly review V2.1 check {"model":"4B","workers":3,"cut":0.6,"source":{"file":"report. v2.json"}}'
OTHER='登记任务 task-b 离线检查 check {"workers":1}'


class JournalImportTests(unittest.TestCase):
    def setUp(self):
        self.m=AgentMemory(":memory:","tester")
        self.addCleanup(self.m.close)

    def test_nested_config_and_paths(self):
        text=TASK+' + script,inputs. script script-1=check.py. inputs logs=log.ndjson. link: task-a -> script-1, script-1 → logs'
        count=import_diary(self.m,"p",[Entry("day",100,text)])
        self.assertEqual(count,5)
        s=self.m.snapshot("p",before=120)
        self.assertEqual(s.task("task-a").defaults["source"]["file"],"report. v2.json")
        self.assertEqual(s.links[1]["destination"],"logs")

    def test_atomic_duplicate_and_conflict(self):
        entry=Entry("item",2,OTHER+"。已采纳 工作台 [日常] → task-b")
        self.assertEqual(import_diary(self.m,"p",[entry]),2)
        self.assertEqual(import_diary(self.m,"p",[entry]),0)
        with self.assertRaises(ValueError):
            import_diary(self.m,"p",[Entry("item",2,OTHER)])
        self.assertEqual(len(self.m.history("p")),2)

    def test_config_and_link_may_not_own_the_same_field(self):
        with self.assertRaisesRegex(ValueError,"overwrite an explicit default"):
            import_diary(self.m,"p",[Entry("entry",1,TASK+" + script,source")])
        self.assertFalse(self.m.history("p"))

    def test_time_scope_and_repair(self):
        entries=[Entry("a",3,TASK),Entry("b",10,'task-a failed err-99 once {"model":"9B"} memory exceeded. task-a repair err-99 {"workers":1}')]
        import_diary(self.m,"p",entries)
        self.assertEqual(self.m.suggest(Request("p",10,"再跑一次")).plan["arguments"]["workers"],3)
        self.assertEqual(self.m.suggest(Request("p",11,"再跑一次")).action,"inspect")
        self.assertEqual(self.m.suggest(Request("p",12,"再跑一次")).plan["arguments"]["workers"],1)
        self.assertEqual(self.m.suggest(Request("p",12,"再跑一次")).plan["arguments"]["model"],"4B")

    def test_preference_is_classified_in_isolation(self):
        msgs=[]
        def parse(s):
            msgs.append(s)
            return "L3",True
        entries=[Entry("a",10,TASK+"\n"+OTHER),Entry("b",80,"视图 task-b 这个页面优先它三天。")]
        import_diary(self.m,"p",entries,generate=parse)
        self.assertEqual(len(msgs),1)
        self.assertTrue(msgs[0].endswith("这个页面优先它三天。"))
        self.assertNotIn("task-b",msgs[0])
        self.assertEqual(self.m.suggest(Request("p",99,"再跑一轮",view="视图")).task,"task-b")
        self.assertEqual(self.m.suggest(Request("p",99,"再跑一轮",view="其他")).action,"clarify")

    def test_unevaluated_is_unknown_and_invalid_not_authority(self):
        entries=[Entry("x",1,TASK+"\n"+OTHER),Entry("y",4,"home task-b make it my default")]
        import_diary(self.m,"p",entries)
        self.assertEqual(self.m.history("p")[-1]["op"],"unclear")
        import_diary(self.m,"q",entries,generate=lambda _:("G",False))
        self.assertEqual(self.m.history("q")[-1]["op"],"invalid")
        self.assertEqual(self.m.suggest(Request("q",30,"再跑一次",view="home")).action,"clarify")

    def test_utterance_ends_at_next_record_not_sentence(self):
        for utterance,sep in [("Try it. Keep my settings. Thanks.",". "),("先试一试。之后再定。","。")]:
            plan=parse_diary("desk",[Entry("a",1,OTHER),
                Entry("b",100,"page task-b "+utterance+sep+"once Other [job] -> task-b")])
            self.assertEqual(plan.rows[1]["text"],utterance)
            self.assertEqual(plan.rows[2]["kind"],"choice")
            self.assertTrue(plan.rows[2]["once"])

    def test_two_preferences_stay_separate(self):
        data=OTHER+"。A task-b 先试一轮。暂时不用长期保留。。B task-b 从明天起按这个来。"
        p=parse_diary("one",[Entry("new",1,data)])
        self.assertEqual([r["view"] for r in p.rows[1:]],["A","B"])
        self.assertEqual(p.rows[1]["text"],"先试一轮。暂时不用长期保留。")

    def test_activity_order_multiplicity_and_once(self):
        entries=[Entry("r",10,TASK),Entry("c",20,"accepted: alpha [blue] -> task-a, alpha [blue] -> task-a\nonce beta [blue] → task-a")]
        import_diary(self.m,"p",entries)
        self.assertEqual(len(self.m.history("p")),4)
        self.assertEqual(len(self.m.snapshot("p",before=100).uses),2)
        self.assertTrue(self.m.history("p")[-1]["once"])

    def test_double_encoded_json_object(self):
        import_diary(self.m,"p",[Entry("x",1,'register qa smoke check "{\\"workers\\":5}"')])
        self.assertEqual(self.m.history("p")[0]["config"],{"workers":5})

    def test_invalid_declaration_or_orphan_cannot_partially_commit(self):
        for bad in ('register abc t run "text"', 'register abc t run {"x":1,"x":2}',
                    '注册任务 abc t run {"x":3', 'unrelated free text',
                    'register abc t run {"x":NaN}', 'accepted out [tag] -> unknown',
                    'link: task-a -> missing','register task-c C test {} + mode,mode'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                import_diary(self.m,"p",[Entry("first",1,TASK),Entry("broken",4,bad)])
            self.assertEqual(self.m.history("p"),[])

    def test_no_authority_from_model_ids(self):
        plan=parse_diary("p",[Entry("s",1,OTHER),Entry("t",5,"仓库 task-b 以后都用它")])
        with self.assertRaises(DiaryError):
            plan.resolve({})
        key,=plan.instructions
        data=plan.resolve({key:('{"task":"not-yours","op":"set"}',True)})
        self.assertEqual(data[-1]["task"],"task-b")
        self.assertEqual(data[-1]["op"],"invalid")

    def test_timezone_and_overlapping_times(self):
        a=Entry.stamped("a","2025-01-01 00:00:00",OTHER)
        b=Entry.stamped("b","2025-01-01T08:00:00+08:00",TASK)
        self.assertEqual(a.time,b.time)
        with self.assertRaises(DiaryError):
            parse_diary("p",[a,b])

    def test_global_config_and_incremental_write(self):
        import_diary(self.m,"a",[Entry("first",1,OTHER)])
        import_diary(self.m,"a",[Entry("next",4,'task-b set_default {"workers":8}\nHome task-b prefer this page')],generate=lambda _:("L",True))
        decision=self.m.suggest(Request("a",10,"再跑一次",view="Home"))
        self.assertEqual(decision.plan["arguments"]["workers"],8)
        self.assertFalse(self.m.history("b"))

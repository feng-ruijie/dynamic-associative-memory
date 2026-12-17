"""The live adapter only learns explicit support, never ordinary reads."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from associative_memory.budget import tokenizer_fingerprint
from associative_memory.config import Config
from associative_memory.embedding import LexicalEncoder
from associative_memory.experience import ExperienceMemory
from associative_memory.retrieval import Retriever
from associative_memory.store import Store
from tokenizer_fixture import use_test_tokenizer


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file=Path(self.temp.name)/'demo.sqlite'
        self.db=Store(self.file)
        self.addCleanup(self.db.close)
        facts=['report weekly memory retrieval', 'run with batch 2', 'test latency dashboard']
        self.enc=LexicalEncoder(facts)
        for i,txt in enumerate(facts):
            k=f'n{i}'
            self.db.add_raw(dict(namespace_id='app',interaction_id=k,content=txt))
            self.db.add_node(dict(namespace_id='app',memory_id=k,content=txt,source_ids=[k]))
        self.cfg=Config(max_selected_nodes=2,budget_bytes=4000)
        self.memory=self.create('weekly')

    def create(self,name,config=None):
        cfg=config or self.cfg
        self.db.create_run(name,'app','dynamic',cfg.to_dict())
        return ExperienceMemory(Retriever(self.db,self.enc,cfg),name)

    def test_reopen_and_no_read_side_effects(self):
        r=self.memory.retrieve('weekly report')
        self.assertIsNone(r.provenance)
        ev=self.memory.accept(r,event_id='run-01',reply='Use batch 2')
        self.assertEqual(ev,self.memory.accept(r,event_id='run-01',reply='Use batch 2'))
        before=self.db.state_hash('app','weekly')
        with Store(self.file) as db:
            other=ExperienceMemory(Retriever(db,self.enc,self.cfg),'weekly')
            got=other.retrieve('weekly')
            self.assertEqual(got.provenance['event_id'],'run-01')
            self.assertIn('Use batch 2',got.context)
            self.assertEqual(got.raw['context'],other.retrieve('weekly',mode='off').context)
            self.assertEqual(before,db.state_hash('app','weekly'))
            self.assertEqual(len(db.list_events('weekly')),1)
            self.assertIsNone(other.retrieve('latency dashboard').provenance)

    def test_mixed_runs_refusal_and_stale_commits_rejected(self):
        r=self.memory.retrieve('weekly report')
        second=self.create('second')
        with self.assertRaises(ValueError):
            second.accept(r,event_id='cross',reply='x')
        with self.assertRaises(ValueError):
            self.memory.accept(r,event_id='refusal',reply="I don't know")
        self.memory.accept(r,event_id='first',reply='batch 2')
        with self.assertRaises(ValueError):
            self.memory.accept(r,event_id='stale',reply='batch 2')
        self.assertIsNone(second.retrieve('weekly').provenance)
        self.assertEqual(self.db.get_run('weekly')['support_step'],1)

    def test_old_queries_and_public_tests_never_enter_history(self):
        r=self.memory.retrieve('weekly report')
        self.db.record_event('weekly',dict(r.raw,phase='public_test',event_id='label',accepted_reply='leak'))
        self.db.record_event('weekly',dict(r.raw,phase='support',event_id='no_response'))
        self.assertIsNone(self.memory.retrieve('weekly report').provenance)
        self.memory.accept(self.memory.retrieve('weekly report'),event_id='approved',reply='Use batch 2')
        self.assertEqual(self.memory.retrieve('weekly').provenance['event_id'],'approved')

    def test_real_token_limit_and_byte_limit_leave_baseline_whole(self):
        use_test_tokenizer(self)
        for name,cfg in [('token',replace(self.cfg,budget_tokens=220,tokenizer_sha256=tokenizer_fingerprint())),
                         ('byte',replace(self.cfg,budget_bytes=500))]:
            mem=self.create(name,cfg)
            r=mem.retrieve('weekly report')
            self.assertTrue(r.raw['selected_ids'])
            mem.accept(r,event_id='long',reply='batch 2 '*400)
            got=mem.retrieve('weekly report')
            self.assertIsNone(got.provenance)
            self.assertEqual(got.context,got.raw['context'])
            self.assertEqual(got.context_hash,got.raw['context_hash'])

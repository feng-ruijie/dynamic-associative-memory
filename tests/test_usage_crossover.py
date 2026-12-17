import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from associative_memory.cli import ROOT
from associative_memory.config import Config
from associative_memory.embedding import LexicalEncoder
from associative_memory.store import Store
from associative_memory.usage_data import DATA
from associative_memory.usage_edge_audit import best_mask, delta, incident
from scripts import usage_bf16_build as build
from scripts import usage_bf16_trial as trial
from scripts.usage_bf16_report import bootstrap
from tokenizer_fixture import use_test_tokenizer


class UsageCrossoverTests(TestCase):
    def test_undirected_incident_and_best(self):
        edges = [dict(node_lo=a, node_hi=b) for a,b in ('ab','ac','bd','cd')]
        self.assertEqual(incident(edges, ['a','b']), edges[:3])
        self.assertEqual(incident(edges, []), [])
        self.assertEqual(best_mask([{'hits': 2}]), 0)
        self.assertEqual(best_mask([{'hits': k} for k in [1,2,2,1]]), 1)
        self.assertEqual(best_mask([{'hits': k} for k in [1,2,2,2]]), 3)
        self.assertEqual(delta(dict(source_ids=['a','b']),dict(source_ids=['a','c']),{'a','c'}),
                         dict(added=['c'], displaced=['b'], recovered_gold=['c'], lost_gold=[]))

    def test_first_seed_requires_its_own_semantic_path(self):
        edges = [dict(node_lo=a,node_hi=b,weight=.18) for a,b in ('ab','ac','ad','bc')]
        static = dict(seeds=['c','b'], ranked=[
            dict(memory_id='a',paths=[dict(kind='semantic',seed_id='c')]),
            dict(memory_id='d',paths=[dict(kind='semantic',seed_id='b')]),
            dict(memory_id='b',paths=[dict(kind='adjacent_turn',seed_id='c')])])
        views = trial.variants(static,edges,edges[:1],Config())
        self.assertEqual(views['dynamic'],edges)
        self.assertEqual(views['gated'],[edges[1]])
        self.assertEqual(views['shuffled_gated'],[])
        self.assertEqual(views['static_plus'],[dict(node_lo='a',node_hi='c',weight=.1)])
        self.assertFalse(trial.primary_links(dict(seeds=[])))

    def test_holdout_is_disjoint(self):
        new = ROOT/'data/usage_holdout'
        prior, tests = trial.inputs(new)
        old = json.loads((DATA/'labels.json').read_text(encoding='utf-8'))
        self.assertFalse(set(old) & set(tests))
        qs = {q['question'] for s in old.values() for q in s['questions']}
        self.assertFalse({v['question'] for t in tests.values() for v in t.values()} & qs)
        self.assertEqual(len(prior),18)
        for scene in build.load_facts(new/'facts.txt')['namespaces']:
            self.assertEqual(len(scene['raw_interactions']),10)
            self.assertEqual(set(scene),{'namespace_id','raw_interactions'})
            self.assertEqual(len(set(prior[scene['namespace_id']]['A']) &
                                 set(prior[scene['namespace_id']]['B'])),1)

    def test_no_partial_or_truncated_result_can_pass(self):
        with self.assertRaises(ValueError):
            build.validate('retained_notes','[{"interaction_id":"r01"}]','{"notes":[]}')
        with self.assertRaises(ValueError):
            build.validate('linking','{"candidates":[]}',
                           '{"links":[{"target_id":"x","relation_type":"same_event"}]}')
        prompts = [[dict(role='system',content='s'),dict(role='user',content='q')]]
        with TemporaryDirectory() as name, patch.object(build, 'generate') as fake:
            path = Path(name)
            fake.side_effect = [([dict(text='bad',finish='length',output_tokens=4096)],1),
                                ([dict(text='ok',finish='eos',output_tokens=2)],2)]
            self.assertEqual(build.respond(None,None,'answer',prompts*2,path),['ok','ok'])
            self.assertEqual([call.args[3] for call in fake.call_args_list],[4096,8192])
            self.assertEqual(build.respond(None,None,'answer',prompts,path),['ok'])
            self.assertEqual(fake.call_count,2)

    def test_frozen_comparison_on_toy_graph(self):
        use_test_tokenizer(self)
        texts = ['red apples','green apples','blue house','red house','green boat']
        cfg = Config(direct_k=4,seed_k=2,max_selected_nodes=3,budget_tokens=128,
                     tokenizer_sha256=trial.tokenizer_fingerprint(),evidence_layout='compact')
        with Store(':memory:') as store:
            for i,text in enumerate(texts):
                store.add_raw(dict(namespace_id='toy',interaction_id=str(i),content=text,
                                   source_order=i,session_id=str(i)))
                store.add_node(dict(namespace_id='toy',memory_id='m'+str(i),content=text,source_ids=[str(i)]))
            trace,rows = trial.compare(store,LexicalEncoder(texts),'toy',cfg,dict(A='red', B='green'),
                                      ['red apples','green apples','house','blue'], 'toy-A-0-128')
            self.assertEqual(len(rows),len(trial.ARMS)*2)
            self.assertEqual([e['pre_step'] for e in trace['events']],[0,1,2,3])
            self.assertEqual(store.get_run('toy-A-0-128-dynamic')['support_step'],4)

    def test_bootstrap_clusters_repeated_measurements(self):
        rows = [dict(group='near',scenario='a'),dict(group='near',scenario='b')]
        self.assertEqual(bootstrap(rows,[.25,-.25]), bootstrap(rows*3,[.25,-.25]*3))

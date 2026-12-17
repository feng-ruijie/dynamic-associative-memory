from unittest import TestCase
from associative_memory.contextual_usage import ContextualUsage, Selection, combine, promote
from associative_memory.feedback_attribution import Attribution
from associative_memory.semantic_replay import SemanticReplay, rescore


class ActivationTests(TestCase):
    def setUp(self):
        self.slate = [Selection(str(i),'Which hotel stored the bicycle?',('door','tag')) for i in range(3)]
        self.h = ContextualUsage(self.slate,retention=.9)
        self.scores={'door':.20,'tag':.19,'first':.9}

    def test_recall_neither_endpoint_in_top_seeds(self):
        paths=self.h.recall_pairs('Which hotel stored the bicycle?', {'first'}, self.scores, 5, 1)
        self.assertEqual(set(paths),{'door','tag'})
        self.assertEqual(paths['tag'][0]['seed_id'],'door')
        self.assertEqual(len(paths['tag'][0]['events']),3)
        self.assertAlmostEqual(paths['tag'][0]['contribution'],.271)
        self.assertEqual(self.h.paths(self.slate[0].query,{'first':.9},self.scores,5),{})

    def test_unrelated_queries_never_wake_edges(self):
        self.assertEqual(self.h.recall_pairs('Mountain paintings',{},self.scores,5,2),{})
        self.assertEqual(self.h.recall_pairs('',{},self.scores,5,2),{})
        self.assertEqual(self.h.recall_pairs(self.slate[0].query,{},self.scores,5,0),{})

    def test_no_ineligible_endpoint_or_duplicate_routes(self):
        for seeds,scores in [({'door'},self.scores),(set(),{'door':1.})]:
            self.assertEqual(self.h.recall_pairs(self.slate[0].query,seeds,scores,5,2),{})
        self.assertEqual(self.h.paths(self.slate[0].query,{'tag':.6},{'tag'},5),{})

    def test_no_self_loops_or_repeated_ids(self):
        with self.assertRaises(ValueError):
            Selection('a','q',('one','one'))
        with self.assertRaises(ValueError):
            ContextualUsage(self.slate*2)
        with self.assertRaises(ValueError):
            Selection('a','q',('a','b'),(1.,float('nan')))
        self.assertEqual(combine([]),0.)
        self.assertAlmostEqual(combine([dict(kind='usage',contribution=.5)]*2),.75)

    def test_adaptive_margin_is_capped_and_preserves_weak_misses(self):
        scores=dict(a=.9,b=.6,c=.56,d=.58,e=.01)
        support=dict(c=.08,d=.06,e=.9)
        kwargs=dict(k=2,slots=1,beta=.25,learning_rate=.1)
        extra=promote(scores,support,**kwargs)
        self.assertEqual(len(extra),1)
        chosen=next(iter(extra))
        self.assertNotEqual(chosen,'e')
        self.assertGreater(scores[chosen]+.25*support[chosen]+extra[chosen],.6)
        self.assertEqual(promote(scores,support,**dict(kwargs,slots=0)),{})
        self.assertEqual(promote(scores,support,**dict(kwargs,beta=0)),{})
        self.assertEqual(promote(scores,{},**kwargs),{})

    def test_answer_credit_needs_positive_non_refusal(self):
        a=Attribution({'x':'The bicycle is at the inn','y':'The code is apple'})
        for text,positive in [('I cannot answer. The code is apple.',True),('apple',False)]:
            self.assertEqual(a.project('q','code?',('x','y'),text,positive=positive).credits,(0.,0.))
        self.assertEqual(a.project('q','code?',('x','y'),'apple',positive=True).credits,(0.,1.))

    def test_semantic_history_can_enter_without_primary_seed(self):
        r=SemanticReplay(self.slate)
        self.assertFalse(r.activate([.95,.9,.8],self.scores,{'first'},allow_unseeded=False))
        paths=r.activate([.95,.9,.8],self.scores,{'first'})
        self.assertEqual(set(paths),{'door','tag'})
        self.assertTrue(all(v['activation']=='history' for v in paths.values()))
        self.assertFalse(r.activate([.4,.35,.2],self.scores,{'first'}))
        self.assertEqual(len(rescore({'first':.9,'second':.8,'door':.2,'tag':.19},paths,
                                    k=2,slots=1,gain=1.)),1)

    def test_semantic_replay_handles_invalid_signal(self):
        r=SemanticReplay(self.slate)
        for x in ([.8,.7],[.8,.7,float('nan')]):
            with self.assertRaises(ValueError):
                r.activate(x,self.scores,{'first'})

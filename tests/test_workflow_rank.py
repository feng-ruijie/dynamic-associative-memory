from copy import deepcopy
from unittest import TestCase

from associative_memory import workflow_rank as wr,workflow_route as route
from associative_memory.action_proposal import consensus
from associative_memory.trace_rank import TraceIndex, Use
from scripts.workflow_trial import freeze,encode


class AssociationChecks(TestCase):
    def test_disagreement_never_runs_an_action(self):
        history=[[dict(message='old',actions=[dict(name=x,keys=[]) for x in ('save','plot')])]]
        conflict=consensus('plot','save',('save','plot'),history)
        self.assertEqual((conflict.action,conflict.candidates),('clarify',('plot','save')))
        same=consensus('plot','plot',('save','plot'),history)
        self.assertEqual(same.action,'suggest')
        self.assertEqual(same.evidence,((0,0),))
        with self.assertRaises(ValueError):
            consensus('save','unknown',('save','plot'),history)

    def test_sparse_query_can_activate_repeated_links(self):
        source={'a':'green bicycle', 'b':'blue helmet', 'c':'brown paper'}
        uses=[Use(str(i),i,'log'+str(i),'which kit','green bicycle and blue helmet',('a','b'))
              for i in range(3)]
        index=TraceIndex(source,uses)
        sim={str(i):.96 for i in range(3)}
        text={e.note:.71 for e in uses}
        recalled=index.retrieve(sim,text,{},mode='paired')
        self.assertEqual({a for a,w in recalled['sources']},{'a','b'})
        self.assertGreater(recalled['features']['co_use'],0)
        self.assertEqual(index.retrieve(sim,text,{},mode='static')['sources'],[])
        low={a:.2 for a in sim}
        self.assertEqual(index.retrieve(low,text,{},mode='paired')['sources'],[])
        self.assertEqual(index.retrieve(sim,text,{},mode='paired',protected={'a','b'})['sources'],[])

    def test_no_self_corroboration_with_several_policies_in_one_request(self):
        uses=[Use('q',0,k,'route','search ferry',('a','b')) for k in ('f1','f2')]
        idx=TraceIndex({'a':'search','b':'ferry'},uses)
        self.assertEqual(idx.pair_counts['a','b'],1)
        for result in idx.signals({'q':1.},{'f1':.2,'f2':.8},{}).values():
            self.assertEqual(result['active'],0)
            self.assertEqual(result['co_use'],0)

    def test_invalid_use_is_rejected(self):
        with self.assertRaises(ValueError):
            TraceIndex({'a':'first'},[Use('q',0,'e','request','answer',('a','bogus'))])
        with self.assertRaises(ValueError):
            TraceIndex({'a':'first'},[Use('q',0,'e','request','answer',('a','a'))])

    def test_no_target_or_future_action_is_an_input(self):
        def row(role,source,content,name=None):
            t=dict(role=role,source_id=source,content=content)
            if name:
                t.update(tool_calls=[dict(function=dict(name=name,arguments='{"x":"private_value"}'))])
            return t
        turns=[row('user','red','earlier'),row('assistant','red','done','plot'),
               row('user','red','again'),row('assistant','red','secret_answer','plot'),
               row('user','red','future'),row('assistant','red','hidden','other'),
               row('user','green','another'),row('assistant','green','ok','save')]
        sample,target=next(freeze.cut(dict(session_id='mytest',turns=turns)))
        self.assertEqual(set(sample['tools']),{'plot','save'})
        self.assertEqual(sample['query'],'again')
        self.assertEqual(target['actual'],'plot')
        for s in ('private_value','future','secret_answer','hidden'):
            self.assertNotIn(s,str(sample))
        self.assertNotIn('focus_index',sample)

    def test_shuffle_retains_scores_that_are_not_link_based(self):
        trace=[[dict(message='normalize table',actions=[dict(name='clean',keys=['table'])])],
               [dict(message='export draft',actions=[dict(name='copy',keys=[])])]]
        original=deepcopy(trace)
        m=wr.WorkflowMemory(trace,['copy','clean'])
        similarity=[.1,.2,.85,.6,.8,.12,.1,.11]
        base=m.evidence('table',similarity)
        shuffled=m.evidence('table',similarity,shuffle=3)
        self.assertEqual(trace,original)
        self.assertNotEqual(base['clean']['association'],shuffled['clean']['association'])
        for k in wr.CONTENT+wr.FREQUENCY:
            self.assertEqual([a[k] for a in base.values()],[a[k] for a in shuffled.values()])
        self.assertEqual(wr.rank(base,{'association':1})[0][0],'clean')
        ep=route.episodes(m,'table',similarity)
        pred=route.route(ep,dict(episode=1.),dict(tool=1.))
        self.assertAlmostEqual(sum(v for k,v in pred),1.)
        self.assertEqual(len(encode.texts(dict(query='table',tools=list(m.tools),history=trace))),len(similarity)+1)
        with self.assertRaises(ValueError):
            m.evidence('table',similarity[:-1])
        with self.assertRaises(ValueError):
            m.evidence('table',similarity+[.123])

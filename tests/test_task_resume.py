from unittest import TestCase
from copy import deepcopy
from associative_memory.task_resume import plan
from scripts.task_resume_dev import DATA, read
from scripts.task_resume_controls import assignments


class TaskResumptionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=read(DATA/'events.json')
        cls.gold=read(DATA/'expected.json')

    def scenario(self,category,world=0):
        return deepcopy(next(r for r in self.cases if self.gold[r['case_id']]['category']==category and
                   self.gold[r['case_id']]['world']==world))

    def test_link_only_counterfactuals(self):
        a,b=[self.scenario('paired_history',i) for i in range(2)]
        self.assertEqual(a['request'],b['request'])
        strip=lambda hist:[{k:v for k,v in e.items() if k!='view'} for e in hist]
        self.assertEqual(strip(a['events']),strip(b['events']))
        self.assertNotEqual(plan(a['events'],a['request'])[0],plan(b['events'],b['request'])[0])
        self.assertEqual(len(list(assignments(a))),20)

    def test_case_id_and_reference_are_not_inputs(self):
        for c in self.cases:
            self.assertEqual(set(c),{'case_id','request','events'})
            self.assertNotIn('expected',c['request'])
            self.assertEqual(plan(c['events'],c['request'])[0],self.gold[c['case_id']]['expected'])

    def test_future_override_cannot_affect_now(self):
        c=self.scenario('after_fix')
        events,q=c['events'],c['request']
        previous=plan(events,q)[0]
        events.append(dict(id='future',kind='cancel',task=previous['task'],time=q['time'],project=q['project']))
        self.assertEqual(plan(events,q)[0],previous)

    def test_uncertainty_and_explicit_instruction(self):
        c=self.scenario('tie')
        q=c['request']
        decision=plan(c['events'],q)[0]
        self.assertEqual(decision['action'],'clarify')
        target=decision['options'][0]
        action=plan(c['events'],dict(q,task=target))[0]
        self.assertEqual((action['action'],action['task']),('propose',target))

    def test_failure_and_running_do_not_start_again(self):
        for category,kind in [('unresolved_failure','inspect'),('already_running','check')]:
            c=self.scenario(category)
            decision=plan(c['events'],c['request'])[0]
            self.assertEqual(decision['action'],kind)
            self.assertEqual(decision['run_id'],c['events'][-1]['run_id'])

    def test_one_off_parameters_do_not_become_defaults(self):
        c=self.scenario('new_override')
        q=c['request']
        temp=plan(c['events'],q)[0]
        saved=plan(c['events'],dict(q,override={}))[0]
        self.assertEqual(temp['arguments']['model'],'27B')
        self.assertEqual(saved['arguments']['model'],'9B')
        self.assertEqual(saved['arguments']['batch'],2)
        self.assertEqual(saved['output'],'fresh')

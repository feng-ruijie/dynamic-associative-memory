import json
import unittest

import numpy as np

from associative_memory.fact_extraction import parse_facts
from associative_memory.fact_retrieval import FactIndex, source_ranks
from scripts.live_atomic_backfill_trial import collect_requests
from scripts.live_locomo_fact_write import assemble_windows, parse_window


class Encoder:
    def encode(self, text):
        return np.array([1.0,0.0])

    def encode_many(self, texts):
        return np.array([[1.0,0.0] if not text.startswith('\n') else [0.5,0.5] for text in texts])


class FactRetrievalTests(unittest.TestCase):
    def test_fusion_gives_only_one_vote_to_each_source_in_a_view(self):
        ranked = [(0.9,1,'a',None),(0.8,1,'a',None),(0.7,2,'b',None),(0.0,3,'c',None)]
        self.assertEqual(source_ranks(ranked,3),{'a':1,'b':2})

    def test_fusion_reads_full_turn_and_prefers_support_from_both_views(self):
        class Ranker(Encoder):
            def encode_many(self,texts):
                scores = {'\nPorto is my home. My dog is small.':0.9,
                          '\nExample passage.':0.8,'\nLisbon is my home.':0.2,
                          'Porto is my home.':0.6,'Lisbon is my home.':0.95}
                return np.array([[scores.get(text,0.4),0.0] for text in texts])

        turns = [dict(turn_id=str(i),seq=i,topic='',content=content) for i,content in enumerate(
            ('Porto is my home. My dog is small.','Example passage.','Lisbon is my home.'),1)]
        facts = {'1':[dict(key='user residence',attribute='user residence',quote='Porto is my home.',value='Porto')],
                 '3':[dict(key='user residence',attribute='user residence',quote='Lisbon is my home.',value='Lisbon')]}
        index = FactIndex(turns,facts,Ranker())
        r = index.recall('Where do I live?',boundary=3,policy='fusion',candidate_limit=3,
                         context_fits=lambda text:'\n' not in text)
        self.assertEqual(r['sources'],['1'])
        self.assertIn('My dog is small.',r['context'])

    def test_attribute_query_adds_a_view_within_the_same_time_boundary(self):
        class Ranker(Encoder):
            def encode(self,text):
                return np.array([0.0,1.0]) if text=='user residence' else np.array([1.0,0.0])

            def encode_many(self,texts):
                lookup = {'\nI live in Porto.':[0.8,0.9],'\nThe subject changed.':[0.9,0.0],
                          '\nI took a trip.':[0.6,0.1],
                          '\nI moved to Lisbon.':[1.0,1.0]}
                return np.array([lookup[t] for t in texts])

        turns = [dict(turn_id=str(i),seq=i,topic='',content=content) for i,content in enumerate(
            ('I live in Porto.','The subject changed.','I took a trip.','I moved to Lisbon.'),1)]
        index = FactIndex(turns,{},Ranker())
        kwargs = dict(boundary=3,policy='fusion',candidate_limit=3,context_fits=lambda t:'\n' not in t)
        self.assertEqual(index.recall('Where before?',**kwargs)['sources'],['2'])
        augmented = index.recall('Where before?',attribute_query='user residence',**kwargs)
        self.assertEqual(augmented['sources'],['1'])
        self.assertNotIn('Lisbon',augmented['context'])

    def test_dialogue_window_keeps_sources_and_delays_fact_visibility(self):
        raw = [dict(turn_id='a',seq=1,speaker='A',session='day1',content='I live in Porto.'),
               dict(turn_id='b',seq=2,speaker='B',session='day1',content='The exam is Tuesday.'),
               dict(turn_id='c',seq=3,speaker='B',session='day2',content='The exam changed.')]
        windows = list(assemble_windows(raw))
        self.assertEqual([[row['turn_id'] for row in w] for w in windows],[['a','b'],['c']])
        reply = '{"facts":[[1,"home","Porto"],[2,"home","Porto"],[3,"exam date","Tuesday"]]}'
        _,facts = parse_window(reply,windows[0])
        self.assertEqual([row['id'] for row in facts],['a'])
        self.assertEqual(facts[0]['facts'][0]['available_at'],2)
        self.assertEqual(facts[0]['facts'][0]['key'],'a home')

    def test_backfill_candidate_turn_numbers_can_be_saved(self):
        notes = [dict(id='old',text='I live in Porto.'),dict(id='new',text='I live in Lisbon.')]
        _,facts = parse_facts('{"facts":[["user residence","Lisbon"]]}',notes[1]['text'])
        result = collect_requests(notes,[dict(persona=0,id='new',seq=2,facts=facts)],Encoder())
        self.assertEqual(json.loads(json.dumps(result))[0]['candidates'][0]['turn'],1)

    def test_backfilled_fact_appears_only_at_discovery_and_keeps_its_source_time(self):
        turns = [dict(turn_id=place,seq=i,topic='',content=f'I live in {place}.')
                 for i,place in enumerate(('Porto','Lisbon','Madrid'),1)]
        old = dict(key='user residence',attribute='user residence',quote='I live in Porto.',value='Porto',
                   available_at=3)
        current = dict(key='user residence',attribute='user residence',quote='I live in Lisbon.',value='Lisbon')
        index = FactIndex(turns,{'Porto':[old],'Lisbon':[current]},Encoder())
        options = dict(policy='linked_atom',candidate_limit=1,context_fits=lambda _:True)
        before = index.recall('Where do I live?',boundary=2,**options)
        after = index.recall('Where do I live?',boundary=3,
                             **dict(options,context_fits=lambda s:'Madrid' not in s))
        self.assertEqual(before['sources'],['Lisbon'])
        self.assertEqual(after['sources'],['Porto','Lisbon'])
        self.assertIn('[Porto] turn 1',after['context'])
        tight = index.recall('Where do I live?',boundary=3,
                             **dict(options,context_fits=lambda s:len(s)<=len(before['context'])))
        self.assertEqual(tight['sources'],['Lisbon'])

    def test_complete_fact_array_survives_a_missing_outer_brace(self):
        status,facts = parse_facts('{"facts":[["user residence","Porto"]]', 'I live in Porto.')
        self.assertEqual(status,'grounded')
        self.assertEqual(facts[0]['quote'],'I live in Porto.')
        self.assertEqual(parse_facts('{"facts":[["user residence","Por', 'I live in Porto.')[1],[])
        fenced = '```json\n{"facts":[["user residence","Porto"]]}\n```'
        self.assertEqual(parse_facts(fenced,'I live in Porto.')[0],'grounded')
        self.assertEqual(parse_facts(fenced,'I live in Rome.')[1],[])

    def test_changes_preserve_the_earlier_state_and_keep_the_source(self):
        notes = [dict(turn_id=place,seq=i,topic='',content=f'I live in {place}. Another fact stays here.')
                 for i,place in enumerate(('Porto','Lisbon','Madrid'),1)]
        facts = {}
        for row in notes:
            place = row['turn_id']
            _, facts[place] = parse_facts(f'{{"facts":[["user residence","{place}"]]}}',row['content'])
        index = FactIndex(notes,facts,Encoder())
        kwargs = dict(boundary=2,candidate_limit=1,context_fits=lambda text: True)
        linked = index.recall('Where do I live?',policy='linked_atom',**kwargs)
        compact = index.recall('Where do I live?',policy='atom',**kwargs)
        self.assertEqual(linked['sources'],['Porto','Lisbon'])
        self.assertEqual(compact['sources'],['Lisbon'])
        self.assertNotIn('Madrid',linked['context'])
        self.assertNotIn('Another fact',linked['context'])
        whole = index.recall('Where do I live?',policy='atom_full',**kwargs)
        self.assertEqual(whole['sources'],compact['sources'])
        self.assertIn('Another fact',whole['context'])
        whole_under_excerpt_limit = index.recall(
            'Where do I live?',policy='atom_full',boundary=2,candidate_limit=1,
            context_fits=lambda context:len(context)<=len(compact['context']),
        )
        self.assertEqual(whole_under_excerpt_limit['sources'],[])
        limited = index.recall('Where do I live?',policy='linked_atom',boundary=2,candidate_limit=1,
                               context_fits=lambda context:len(context)<=len(compact['context']))
        self.assertEqual(limited,compact)

    def test_unverifiable_fact_cannot_be_indexed(self):
        row = dict(turn_id='s1',seq=1,topic='',content='I live in Porto.')
        fact = dict(key='user residence',attribute='user residence',value='Rome',quote='I live in Rome.')
        with self.assertRaisesRegex(ValueError,'verifiable'):
            FactIndex([row],{'s1':[fact]},Encoder())

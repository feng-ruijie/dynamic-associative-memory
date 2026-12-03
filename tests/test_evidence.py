from unittest import TestCase
from associative_memory.evidence import calendar_hint, source_context, include_adjacent
from associative_memory.reader import is_refusal
from associative_memory.embedding import LexicalEncoder, representation
from associative_memory.config import Config
from associative_memory.retrieval import Retriever
from associative_memory.evidence import compact_config
from associative_memory.store import Store


class EvidenceTests(TestCase):
    def test_relative_date_is_anchored_to_turn_and_does_not_change_quote(self):
        stamp='4:04 pm on 1 March, 2024'
        self.assertEqual(calendar_hint('yesterday',stamp),'yesterday = 29 February 2024')
        self.assertEqual(calendar_hint('yesterday','unknown'),'')
        raw=dict(content='I went yesterday.', recorded_at=stamp, speaker_id='A', source_order=2)
        text, ids=source_context([{'source_ids':['r']},{'source_ids':['r']}],{'r':raw})
        self.assertEqual(ids,['r'])
        self.assertEqual(text.count(raw['content']),1)
        self.assertIn('29 February 2024',text)

    def test_neighbors_use_same_session_even_at_boundary(self):
        ids=['a','b','c']; notes={i:{'source_ids':[i]} for i in ids}
        sources={i:{'session_id':'s1' if i!='c' else 's2','source_order':n} for n,i in enumerate(ids)}
        result=include_adjacent([{'memory_id':'b','score':.9,'semantic_score':.9,'paths':[]}],notes,sources,['b'])
        self.assertEqual([r['memory_id'] for r in result],['b','a'])

    def test_refusal_synonyms_and_substantive_negation(self):
        for value in ['Unknown.','That detail was not specified.', 'No mention of a plate.', '无法确定']:
            self.assertTrue(is_refusal(value))
        for value in ['No','May 2023','She did not attend the concert.']:
            self.assertFalse(is_refusal(value))

    def test_compact_feedback_rebuilds_exact_chronological_source_context(self):
        with Store(':memory:') as store:
            for n, content in enumerate(['When did the train leave?', 'Yesterday.']):
                sid = str(n)
                store.add_raw(dict(namespace_id='test', interaction_id=sid, content=content,
                                   session_id='session', source_order=n, recorded_at='1:25 pm on 9 July, 2023'))
                store.add_node(dict(namespace_id='test', memory_id='m'+sid, content=content,
                                    source_ids=[sid]))
            cfg = compact_config(Config())
            encoder = LexicalEncoder([representation(r) for r in store.list_nodes('test')])
            store.create_run('r','test','dynamic',cfg.to_dict())
            retriever = Retriever(store,encoder,cfg)
            query = retriever.retrieve('r','train')
            self.assertEqual(query['source_ids'], ['0','1'])
            self.assertIn('08 July 2023', query['context'])
            store.record_event('r',dict(query,phase='support',event_id='support-1'))
            self.assertEqual(len(store.list_usage_edges('r')),1)
            before = store.state_hash('test','r')
            self.assertIn('Yesterday.', retriever.retrieve('r','train')['context'])
            self.assertEqual(before, store.state_hash('test','r'))

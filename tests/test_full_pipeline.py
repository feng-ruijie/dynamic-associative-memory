import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from associative_memory import budget
from associative_memory.formation import extract_batch, form_retained_notes
from associative_memory.full_demo import answer_metrics
from associative_memory.store import Store
from associative_memory.config import Config
from associative_memory.embedding import LexicalEncoder, representation
from associative_memory.retrieval import Retriever, build_context


class FakeCache:
    def __init__(self, value): self.value=value; self.requests=[]
    def chat(self,messages,*args):
        self.requests.append(messages)
        return {'message':{'content':json.dumps(self.value,ensure_ascii=False)}}


class PipelineTests(unittest.TestCase):
    def test_source_quotes_are_copied_not_regenerated(self):
        raw=[dict(interaction_id='r1',content='甲项目由小李负责，周五发布。')]
        cache=FakeCache({'memories':[dict(content='甲项目周五发布。',memory_type='event',source_ids=['r1'],entity_keys=['甲项目','幻觉实体'])]})
        node=extract_batch(cache,raw)[0]
        self.assertEqual(node['source_quotes'],[raw[0]['content']])
        self.assertEqual(node['entity_keys'],['甲项目'])
        cache.value['memories'][0]['source_ids']=['gold_source']
        with self.assertRaises(ValueError): extract_batch(cache,raw)

    def test_missing_model_metadata_does_not_delete_evidence(self):
        payload={'namespaces':[{'namespace_id':'n','raw_interactions':[dict(namespace_id='n',interaction_id='r1',content='甲项目由小李负责，周五发布。')],
                               'memories':[{'content':'GOLD_SECRET'}],'semantic_edges':[]}]}
        cache=FakeCache({'notes':[]})
        with Store(':memory:') as store:
            audit=form_retained_notes(store,cache,payload)
            self.assertEqual(len(store.list_nodes('n')),1)
            self.assertEqual(store.list_nodes('n')[0]['content'],payload['namespaces'][0]['raw_interactions'][0]['content'])
            self.assertEqual(audit[0]['metadata_missing_count'],1)
        self.assertNotIn('GOLD_SECRET',str(cache.requests))

    def test_tokenizer_is_pinned_and_counts_tokens_not_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'tokenizer.json'
            tok=Tokenizer(WordLevel({'[UNK]':0,'hello':1,'world':2},unk_token='[UNK]'));tok.pre_tokenizer=Whitespace();tok.save(str(path))
            with patch.object(budget,'TOKENIZER_PATH',path):
                fingerprint=budget.tokenizer_fingerprint()
                self.assertEqual(budget.count_tokens('hello world',fingerprint),2)
                with self.assertRaises(ValueError):budget.count_tokens('hello','0'*64)
        budget._tokenizer.cache_clear()

    def test_answer_metrics_do_not_treat_substring_as_exact(self):
        self.assertEqual(answer_metrics('不知道',['小林'])['exact_match'],0)
        self.assertEqual(answer_metrics('负责人是小林',['小林'])['exact_match'],0)
        self.assertEqual(answer_metrics('小林。',['小林'])['exact_match'],1)

    def test_exact_token_budget_and_event_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'tokenizer.json'
            tok=Tokenizer(WordLevel({'[UNK]':0,'hello':1},unk_token='[UNK]'));tok.pre_tokenizer=Whitespace();tok.save(str(path))
            with patch.object(budget,'TOKENIZER_PATH',path), Store(':memory:') as store:
                fingerprint=budget.tokenizer_fingerprint()
                store.add_raw(dict(namespace_id='n',interaction_id='r',content='hello world'))
                store.add_node(dict(namespace_id='n',memory_id='m',content='hello',source_ids=['r']))
                node=store.get_node('n','m');raw=store.get_raw('n','r')
                context,_=build_context([node],{'r':raw})
                size=budget.count_tokens(context,fingerprint)
                encoder=LexicalEncoder([representation(node)])
                cfg=Config(budget_tokens=size,tokenizer_sha256=fingerprint)
                store.create_run('yes','n','vector',cfg.to_dict())
                result=Retriever(store,encoder,cfg).retrieve('yes','hello')
                self.assertEqual(result['selected_ids'],['m'])
                self.assertEqual(result['context_tokens'],size)
                with self.assertRaises(ValueError):
                    store.record_event('yes',dict(result,event_id='bad',phase='query',context_tokens=size-1))
                smaller=Config(budget_tokens=size-1,tokenizer_sha256=fingerprint)
                store.create_run('no','n','vector',smaller.to_dict())
                self.assertEqual(Retriever(store,encoder,smaller).retrieve('no','hello')['selected_ids'],[])
        budget._tokenizer.cache_clear()


if __name__=='__main__': unittest.main()

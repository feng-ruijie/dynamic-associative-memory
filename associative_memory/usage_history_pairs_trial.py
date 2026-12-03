"""Hold each question fixed while changing which topic appeared in earlier use."""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from .budget import tokenizer_fingerprint
from .cli import read_json, write_json
from .config import Config
from .embedding import LexicalEncoder
from .model_cache import EMBED_MODEL, ModelCache, ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import CHRONOLOGY, digest
from .usage_study import FrozenEdges


DATA = ROOT/'data/usage_history_pairs/scenarios.txt'
TEST_WIDTHS = (2,6)
SUPPORT_CAPS = (2,3)
TOPICS = ('A','B')


def load_scenarios(path):
    content = '\n'.join(line for line in path.read_text(encoding='utf-8').splitlines()
                        if not line.startswith('#'))
    scenarios = {}
    for block in content.strip().split('\n\n'):
        namespace,facts,history_a,history_b,queries = block.splitlines()
        turns = facts.split(' | ')
        histories = {topic:text.split(' | ') for topic,text in zip(TOPICS,(history_a,history_b))}
        if namespace in scenarios or len(turns)!=10 or any(len(rows)!=4 for rows in histories.values()):
            raise ValueError(f'Invalid history scenario {namespace}')
        records = [dict(namespace_id=namespace,interaction_id=f'r{position:02}',source_order=i,
                        session_id=f's{i//2+1}',recorded_at=f'2026-01-{i//2+1:02}',
                        speaker_role='user',speaker_id='我',content=turns[position-1])
                   for i,position in enumerate(CHRONOLOGY)]
        questions = {}
        for topic,line in zip(TOPICS,queries.split(' | '),strict=True):
            question,references,answer = line.split(' / ')
            evidence = [int(i) for i in references.split(',')]
            allowed = (1,2,3) if topic=='A' else (4,5,6)
            if set(evidence)!=set(allowed) or not answer:
                raise ValueError(f'Each topic needs its separate evidence chain: {namespace}')
            questions[topic] = dict(question=question,gold=[f'r{i:02}' for i in evidence],answer=answer)
        all_prompts = histories['A']+histories['B']+[q['question'] for q in questions.values()]
        if len(set(all_prompts))!=10:
            raise ValueError(f'Repeated support or evaluation prompt: {namespace}')
        scenarios[namespace] = dict(facts=records,support=histories,questions=questions)
    if len(scenarios)!=12:
        raise ValueError('Expected twelve paired scenarios')
    return scenarios


def histories(store, namespace, support, encoder, cfg):
    learned = {}
    for cap in SUPPORT_CAPS:
        training = replace(cfg,max_selected_nodes=cap)
        engine = Retriever(store,encoder,training)
        for topic,questions in support.items():
            rid = f'{namespace}-learn-{topic}-{cap}'
            store.create_run(rid,namespace,'dynamic',training.to_dict())
            for i,question in enumerate(questions):
                selection = engine.retrieve(rid,question)
                store.record_event(rid,dict(selection,phase='support',event_id=f'support-{i}'))
            learned[cap,topic] = store.list_usage_edges(rid)
    return learned


def retrieve(scenarios, encoder, cfg):
    pending = []
    with Store(':memory:') as store:
        for namespace,scene in scenarios.items():
            for record in scene['facts']:
                store.add_raw(record)
                sid = record['interaction_id']
                store.add_node(dict(namespace_id=namespace,memory_id='m'+sid[1:],
                                    content=record['content'],source_ids=[sid]))
            learned = histories(store,namespace,scene['support'],encoder,cfg)
            for width in TEST_WIDTHS:
                test = replace(cfg,direct_k=width)
                static_id = f'{namespace}-test-static-{width}'
                dynamic_id = f'{namespace}-test-history-{width}'
                store.create_run(static_id,namespace,'static',test.to_dict())
                store.create_run(dynamic_id,namespace,'dynamic',test.to_dict())
                engine = Retriever(store,encoder,test)
                frozen = store.state_hash(namespace,dynamic_id)
                for topic,example in scene['questions'].items():
                    question = example['question']
                    static = engine.retrieve(static_id,question)
                    wrong = 'B' if topic=='A' else 'A'
                    if engine.retrieve(dynamic_id,question)['context']!=static['context']:
                        raise ValueError('Static and empty-history controls differ')
                    for cap in SUPPORT_CAPS:
                        outcomes = {'static':static}
                        for tag,key in [('aligned',topic),('unrelated',wrong)]:
                            view = FrozenEdges(store,dynamic_id,learned[cap,key])
                            outcomes[tag]=Retriever(view,encoder,test).retrieve(dynamic_id,question)
                        if any(r['context_tokens']>cfg.budget_tokens for r in outcomes.values()):
                            raise ValueError('A context exceeded the matched budget')
                        pending.append(dict(namespace=namespace,topic=topic,question=question,
                                            support_cap=cap,test_width=width,
                                            **{k:dict(sources=v['source_ids'],tokens=v['context_tokens'])
                                               for k,v in outcomes.items()}))
                if store.state_hash(namespace,dynamic_id)!=frozen:
                    raise ValueError('Evaluation updated a learned trace')
    return pending


def summarize(rows):
    table = {}
    for width in TEST_WIDTHS:
        table[str(width)] = {}
        for cap in SUPPORT_CAPS:
            current = [r for r in rows if r['test_width']==width and r['support_cap']==cap]
            stats = {}
            contrasts = defaultdict(list)
            for method in ('static','aligned','unrelated'):
                stats[method]=dict(recall=100*mean(r[method]['recall'] for r in current),
                                   complete=100*mean(r[method]['complete'] for r in current))
            for row in current:
                contrasts[row['namespace']].append(row['aligned']['recall']-row['unrelated']['recall'])
            means = np.asarray([mean(v) for v in contrasts.values()])
            draws = np.random.default_rng(42).choice(means,(10000,len(means)),replace=True).mean(axis=1)
            stats['aligned_minus_unrelated']=dict(points=100*float(means.mean()),
                                                   scene_interval=[100*float(q) for q in np.quantile(draws,[.025,.975])])
            table[str(width)][str(cap)] = stats
    return table


def experiment(data, out, semantic):
    scenarios = load_scenarios(data)
    cache = ModelCache(max_calls=500) if semantic else None
    encoder = SemanticEncoder(cache) if cache else LexicalEncoder([
        row['content'] for scene in scenarios.values() for row in scene['facts']])
    cfg = Config(direct_k=6,seed_k=2,max_selected_nodes=3,budget_tokens=128,budget_bytes=16000,
                 tokenizer_sha256=tokenizer_fingerprint(),encoder_id=encoder.model_id,evidence_layout='compact',
                 beta_semantic=0.12,embedding_digest=cache.digests[EMBED_MODEL] if cache else '')
    plan = dict(data_sha256=digest(data),code_sha256=digest(Path(__file__)),scenarios=len(scenarios),
                test_widths=TEST_WIDTHS,support_caps=SUPPORT_CAPS,config=cfg.to_dict(),
                method='Chronologically interleave two distinct topic chains in each scenario. '
                       'Keep the facts fixed and replay four requests from either topic.',
                scope='Source-only notes, no content edges. Synthetic evidence retrieval test; no answers are generated.')
    # Serialize tuples as lists so resume uses the exact same protocol.
    plan['test_widths'],plan['support_caps'] = list(TEST_WIDTHS),list(SUPPORT_CAPS)
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('The paired history protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    cases = retrieve(scenarios,encoder,cfg)
    for row in cases:
        gold = set(scenarios[row['namespace']]['questions'][row['topic']]['gold'])
        row['gold']=sorted(gold)
        for arm in ('static','aligned','unrelated'):
            result = row[arm]
            found = set(result['sources'])&gold
            result.update(recall=len(found)/len(gold),complete=found==gold)
    stats = summarize(cases)
    write_json(out/'recall.json',dict(protocol=plan,tables=stats,cases=cases,calls=cache.log if cache else [],cloud_calls=0))
    print(encoder.model_id,stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--semantic',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.data,args.output,args.semantic)

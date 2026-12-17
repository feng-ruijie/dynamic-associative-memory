"""Offline mechanism audit of the three frozen first-response LoCoMo systems."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
import sqlite3

import numpy as np

from associative_memory import evidence, retrieval
from associative_memory.config import Config
from associative_memory.model_cache import SemanticEncoder
from associative_memory.store import Store
from .report import ROOT, read, write, digest, rel

BASE = ROOT/'runs/locomo-deepseek-96-20261212'
OUT = ROOT/'runs/locomo-mechanisms-20261213'
EXPERIMENTS = ROOT/'benchmarks/reproduction/experiments'
ARMS = ('raw_hybrid', 'metadata_hybrid', 'project', 'no_adjacent', 'no_bm25')


def project_arms(db, engine, rid, question, frozen):
    def query():
        return engine.retrieve(rid, question)

    result = {'project':query()}
    if result['project'] != frozen:
        raise ValueError('Original project ranking, selection or context did not reproduce')
    with patch.object(db,'list_semantic_edges',return_value=[]):
        result['metadata_hybrid'] = query()
        # Use the saved raw-text embedding for both dense rankings, and raw text for BM25.
        def raw(note):
            return note['content']
        with patch.object(evidence,'representation',raw), patch.object(retrieval,'representation',raw):
            result['raw_hybrid'] = query()
    with patch.object(retrieval,'include_adjacent',lambda ranked,*args:ranked):
        result['no_adjacent'] = query()
    with patch.object(evidence,'_bm25',lambda q,docs:dict.fromkeys(docs,0.0)):
        result['no_bm25'] = query()
    return result


def amem_mapping(ns, sample):
    # Never load the upstream pickles. Match fixed timestamp, speaker, and the exact author turn.
    data=sample['conversation']
    by_text=defaultdict(list)
    for name,seq in data.items():
        if not isinstance(seq,list) or not name.startswith('session_'):
            continue
        for t in seq:
            line=t.get('text','')
            if 'img_url' in t and 'blip_caption' in t:
                line=('['+'Image: '+t['blip_caption']+'] '+line).rstrip() if not line else '[Image: '+t['blip_caption']+'] '+line
            value=data[name+'_date_time']+'memory content: Speaker '+t['speaker']+'says : '+line
            by_text[value].append(t['dia_id'])
    return by_text


def measure(ids, gold, valid):
    hits=gold.intersection(ids)
    return dict(selected=ids,found=sorted(hits),recall=len(hits)/len(gold) if valid else None,
                complete=(hits==gold) if valid else None)


def compare(rows, a, b):
    valid=[r for r in rows if r['valid']]
    delta=[r[a]['recall']-r[b]['recall'] for r in valid]
    return dict(n=len(valid),delta_pp=100*mean(delta),better=sum(d>0 for d in delta),
                tied=delta.count(0),worse=sum(d<0 for d in delta),
                changed_contexts_all_96=sum(r[a]['context_hash']!=r[b]['context_hash'] for r in rows))


def stats(rows):
    valid=[r for r in rows if r['valid']]
    arms={}
    for k in (*ARMS,'lightmem','amem'):
        arms[k]=dict(n=len(valid),recall=100*mean(r[k]['recall'] for r in valid),
                     complete=sum(r[k]['complete'] for r in valid),
                     mean_records=mean(len(r[k]['selected']) for r in rows),
                     mean_unique_sources=mean(len(set(r[k]['selected'])) for r in rows))
    return arms


def run():
    start=perf_counter()
    inputs={}
    def checked(file):
        inputs[rel(file)]=digest(file)
        return read(file)
    plan=checked(BASE/'protocol.json')
    data=ROOT/'data/locomo/locomo10.json'
    assert digest(data)==plan['source_sha256']
    corpus=checked(data)
    report=checked(EXPERIMENTS/'locomo-deepseek-flash-96-20261213.json')
    for name,h in report['artifacts'].items():
        assert digest(ROOT/name)==h, name
    labels={(v['ns'],v['index'],v['method']):v for v in checked(BASE/'question-review.json')}
    rows=[]
    for ns,spec in plan['cohort'].items():
        sample=corpus[spec['profile']]
        texts=amem_mapping(ns,sample)
        ids={x for items in texts.values() for x in items}
        assert len(ids)==spec['turns']
        results={m:{q['index']:q for q in checked(BASE/m/ns/'answers.json')} for m in plan['methods']}
        path=BASE/'project'/ns
        build=checked(path/'build.json')
        bank=checked(BASE/'lightmem'/ns/'post.json')
        cfg=Config(**build['config'])
        enc=SemanticEncoder(None)
        for kind in ('documents','queries'):
            arrays=path/(kind+'.npz')
            inputs[rel(arrays)]=digest(arrays)
            with np.load(arrays) as vectors:
                enc.memory.update(zip(vectors['texts'].tolist(),vectors['vectors'],strict=True))
        snap=path/'graph.sqlite'
        inputs[rel(snap)]=digest(snap)
        assert inputs[rel(snap)]==build['sha256']
        with closing(sqlite3.connect(snap.as_uri()+'?mode=ro',uri=True)) as src,Store(':memory:') as db:
            src.backup(db.conn)
            db.conn.execute('PRAGMA query_only=ON')
            rid=ns+'__compact_paired'
            assert db.state_hash(ns,rid)==build['state'] and db.get_run(rid)['mode']=='static'
            assert not db.list_usage_edges(rid)
            engine=retrieval.Retriever(db,enc,cfg)
            mapping={n['memory_id']:n['source_ids'][0] for n in db.list_nodes(ns)}
            assert set(mapping.values())==ids
            for i in spec['indices']:
                q=sample['qa'][i]
                gold=set(q.get('evidence',[]))
                valid=bool(gold) and gold<=ids
                row=dict(ns=ns,index=i,category=q['category'],question=q['question'],reference=q['answer'],
                         gold=sorted(gold),valid=valid)
                row['answers']={m:{k:labels[ns,i,m][k] for k in ('candidate','semantic','reason','input_tokens','output_tokens')}
                                for m in plan['methods']}
                project=results['project'][i]
                variants=project_arms(db,engine,rid,q['question'],project['retrieval'])
                for arm,result in variants.items():
                    row[arm]=dict(**measure(result['source_ids'],gold,valid),tokens=result['context_tokens'],
                                  context_hash=result['context_hash'])
                row['project'].update(citations=project['citations'],
                      calendar_lines=[l for l in project['retrieval']['context'].splitlines() if '(calendar:' in l and any(l.startswith('['+s+']') for s in gold)],
                      gold_ranks={mapping[r['memory_id']]:j for j,r in enumerate(project['retrieval']['ranked'],1)
                                  if mapping[r['memory_id']] in gold})
                a=results['amem'][i]
                entries=a['context'].split('talk start time:')[1:]
                anchors=[s.split('memory context:',1)[0] for s in entries]
                unknown=[s for s in anchors if len(texts[s])!=1]
                if unknown:
                    raise ValueError(f'Ambiguous upstream note in {ns}: {unknown[0][:140]}')
                amids=[texts[s][0] for s in anchors]
                assert len(amids)>=10 and set(a['references']['sources'])<=set(amids)
                row['amem']=dict(**measure(amids,gold,valid),keywords=a['references']['keywords'],
                                 direct_ids=a['references']['sources'],characters=len(a['context']),
                                 metadata_characters=sum(len(s.split('memory context:',1)[1]) for s in entries))
                notes=results['lightmem'][i]['evidence']
                light_ids=[e['payload']['anchor_dia_id'] for e in notes]
                assert set(light_ids)<=ids and len(notes)==60
                row['lightmem']=dict(**measure(light_ids,gold,valid),
                    in_bank=sorted(gold.intersection(n['anchor_dia_id'] for n in bank.values())))
                rows.append(row)
            assert db.state_hash(ns,rid)==build['state'] and digest(snap)==build['sha256']
    assert len(rows)==96 and sum(r['valid'] for r in rows)==91
    pair={}
    for a,b in [('project','lightmem'),('lightmem','project'),('project','amem'),('amem','project')]:
        cases=[r for r in rows if r['answers'][a]['semantic']=='CORRECT' and r['answers'][b]['semantic']=='WRONG']
        pair[a+'_over_'+b]=dict(n=len(cases),category=dict(Counter(r['category'] for r in cases)),
            coverage=stats(cases),by_id=[(r['ns'],r['index']) for r in cases],
            both_have_all_sources=sum(r[a]['complete'] and r[b]['complete'] for r in cases if r['valid']))
    def totals(field):
        return sum(r['amem'][field] for r in rows)
    edges=report['costs']['by_phase']
    cost={k:{s:sum(v[s] for name,v in edges.items() if name.endswith('/'+k))
             for s in ('calls','input_tokens','output_tokens','estimated_cny')}
          for k in ('linking','retained_notes','analysis','evolution','extract','update')}
    total=sum(len(r['amem']['selected']) for r in rows)
    unique=sum(len(set(r['amem']['selected'])) for r in rows)
    result=dict(status='complete retrospective frozen-output audit',recorded_at=datetime.now().astimezone().isoformat(),
                original_run=rel(BASE),model=plan['model'],config=cfg.to_dict(),
                question_count=len(rows),valid_sources=sum(r['valid'] for r in rows),
                original_results=report['scores'],paired_wins=pair,
                source_metrics=stats(rows),by_category={k:stats([r for r in rows if r['category']==k]) for k in range(1,5)},
                changes={a+'_vs_'+b:compare(rows,a,b) for a,b in [
                    ('metadata_hybrid','raw_hybrid'),('project','metadata_hybrid'),
                    ('project','no_bm25'),('project','no_adjacent')]},
                amem_context=dict(entries=total,unique_within_question=unique,repeat_pct=100*(total-unique)/total,
                    metadata_share_characters_pct=100*totals('metadata_characters')/totals('characters')),
                time_gold_calendar_hints=sum(bool(r['project']['calendar_lines']) for r in rows if r['category']==2),
                stage_cost=cost,prior_api_costs=report['costs']['by_method_stage'],
                limitations=['No answer regeneration or relabeling. Complete stored project retrieval dictionaries reproduced for all 96. '
                 'Comparisons without an input channel change evidence recall only. No assertion about their QA accuracy.',
                 'Use original evidence IDs without splitting malformed annotations. Recall in percent, completeness as count. '
                 'For LightMem use anchor_dia_id, not semantic entailment. For A-MEM reconstruct full expanded note IDs from exact source and timestamp. '
                 'Metadata characters count context/keyword/tag region; repeated occurrences counted within question. Neither is a measure of wasted tokens.',
                 'Raw hybrid merges both dense paths on original text plus raw BM25. All variants retain fixed project budget. '
                 'No BM25 removes the lexical term without retuning, no adjacent skips same-session neighbor expansion.'],
                new_cost=dict(input_tokens=0,output_tokens=0,model_calls=0,build_seconds=0),
                elapsed_seconds=perf_counter()-start,inputs_sha256=inputs)
    OUT.mkdir(exist_ok=False)
    write(OUT/'cases.json',rows)
    result['artifacts']={rel(f):digest(f) for f in (Path(__file__),OUT/'cases.json')}
    write(OUT/'summary.json',result)
    write(EXPERIMENTS/(OUT.name+'.json'),result)
    print(result['source_metrics'],result['changes'],result['amem_context'],result['stage_cost'])


if __name__=='__main__':
    run()

"""Check the preregistered date-reader adjustment on development and fresh questions."""
import argparse
from pathlib import Path
from statistics import mean

from .budget import tokenizer_fingerprint, count_tokens
from .calendar_reader import calendar_answer, _ASK_TIME
from .cli import write_json
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE,digest,read
from .official_pilot_report import author_scorer,compact_ids
from .reader import is_refusal


def trial(run):
    spec=read(run/'calendar_protocol.json')
    if digest(Path(__file__).with_name('calendar_reader.py'))!=spec['method_hash']:
        raise ValueError('Calendar method changed after declaration')
    inputs=read(SOURCE)
    QA,score=author_scorer()
    fp=tokenizer_fingerprint()
    results={}
    for dataset in ('dev','fresh'):
        if dataset=='dev':
            import json
            prior=ROOT/'runs/opt_conv30_paired/results.jsonl'
            records=[r for r in map(json.loads,prior.read_text(encoding='utf8').splitlines()) if r['mode']=='after']
            cases=[(int(r['query_id'][1:]),r['retrieval'],r['answer']['answer']) for r in records]
            name,window,temp,output='conv-30',4096,0,384
        else:
            indices=read(run/'protocol.json')['questions']
            cases=[]
            for i in indices:
                r=read(run/f'q{i:04}.json')
                if r['category']==5:continue
                context=r['ours']['context']
                cases.append((i,dict(context=context,source_ids=compact_ids(context)),r['ours']['answer']))
            name,window,temp,output='conv-26',16384,0.7,2048
        cache=ModelCache(context_length=window)
        golds=next(s['qa'] for s in inputs if s['sample_id']==name)
        rows=[]
        for i,context,previous in cases:
            q=golds[i];question=q['question']
            active=bool(_ASK_TIME.search(question))
            if active:
                val,new_ctx,_=calendar_answer(cache,context,question,2000,fp,temperature=temp,max_output=output)
                new=val['answer']
            else:new,new_ctx=previous,context['context']
            if count_tokens(new_ctx,fp)>2000 or compact_ids(new_ctx)!=context['source_ids']:
                raise ValueError('Changed evidence or exceeded budget')
            label=QA(question,q['answer'],q['evidence'],q['category'])
            rows.append(dict(qid=f'q{i:04}',question=question,reference=str(q['answer']),category=q['category'],
                previous=previous,candidate=new,old_f1=score(previous,label)[1]['f1'],new_f1=score(new,label)[1]['f1'],
                active=active,evidence_ids=context['source_ids'],annotated_context=new_ctx if active else None,
                candidate_cache_key=cache.log[-1]['key'] if active else None))
        results[dataset]=dict(n=len(rows),changed_reader=sum(r['active'] for r in rows),old=100*mean(r['old_f1'] for r in rows),
            new=100*mean(r['new_f1'] for r in rows),old_refusals=sum(is_refusal(r['previous']) for r in rows),
            new_refusals=sum(is_refusal(r['candidate']) for r in rows),cases=rows,receipt_log=cache.log)
    improved=all(s['new']>s['old'] and s['new_refusals']<=s['old_refusals'] for s in results.values())
    results['promote']=improved
    write_json(run/'calendar_trial.json',results)
    print({k:{a:s[a] for a in ('n','changed_reader','old','new','old_refusals','new_refusals')} for k,s in results.items() if k!='promote'}, 'promote=',improved)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    trial(a.run)

"""Check every new and reused response and score the fixed-pool ablations."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
from collections import Counter
from . import recheck,ablate
from scripts.trace_holdout import report as prior
from scripts.contextual_trial.common import read,digest,now
from scripts.contextual_trial.verify_pilot import receipts
from scripts.friends_bench import infer
from scripts.friends_bench.report import save,csv_bytes
import json

ROOT=prior.ROOT
OUT=ROOT/'runs/dialsim-cue-audit-20261214'
EXP=ROOT/'benchmarks/reproduction/experiments/dialsim-cue-ablation-20261214.json'


def inspect(ns):
    d=OUT/ns
    old=prior.OUT/ns
    for mark in ('sealed','answered','graded'):
        assert all(digest(d/f)==v for f,v in read(d/(mark+'.json'))['hashes'].items())
    assert read(d/'plan.json')==read(OUT/'plan.json')
    assert read(d/'plan.json')['engine']==digest(Path(ablate.__file__))
    assert read(d/'plan.json')['reference']==digest(prior.OUT/'lock.json')
    assert read(d/'answered.json')['model']['dtype']=='torch.bfloat16'
    assert read(d/'answered.json')['code']==digest(OUT/'generate.py')==digest(prior.OUT/'generate.py')
    assert read(d/'grade-lock.json')['code']==digest(Path(recheck.__file__))
    assert read(d/'graded.json')['model']['dtype']=='torch.bfloat16'
    assert read(d/'sealed.json')['time']<read(d/'answered.json')['time']<read(d/'grade-lock.json')['time']
    assert read(d/'refs.json')==read(old/'refs.json')
    assert read(OUT/(ns+'.test.json'))==read(prior.OUT/(ns+'.test.json'))
    rows,jobs,reused,pending,_=ablate.derive(OUT,ns)
    assert rows==read(d/'retrieval.json') and jobs==read(d/'requests.json')
    assert pending==read(d/'pending.json') and reused==read(d/'reused.json')
    answers={r['key']:r for b in infer.lines(d/'answers.jsonl') for r in b['rows']}
    assert len(answers)==len(pending) and not answers.keys()&reused.keys()
    assert all(r['messages']==answers[r['key']]['messages'] for r in pending)
    answers.update(reused)
    assert answers==read(d/'complete.json')
    queue,cached,mapping=recheck.work(OUT,ns)
    results={r['key']:r for b in infer.lines(d/'judge27.jsonl') for r in b['rows']}
    assert len(results)==len(queue) and not results.keys()&cached.keys()
    assert all(results[j['key']]['messages']==j['messages'] for j in queue)
    results.update(cached)
    verdict={k:{m:True if j=='exact' else infer.parse(results[j]['text']) for m,j in entry.items()}
             for k,entry in mapping.items()}
    assert verdict==read(d/'verdict.json')
    assert all(r['padded_input']+r['limit']<=16000 for r in [*answers.values(),*results.values()])
    cost=dict(reader=receipts(d/'answers.jsonl'),judge=receipts(d/'judge27.jsonl'),
              reused_answers=len(reused),reused_judges=len(cached),sealed=read(d/'sealed.json'),
              inference=read(d/'answered.json'),graded=read(d/'graded.json'))
    return rows,answers,verdict,cost


def summarize(rows):
    stats={}
    for m in ablate.ARMS:
        cases=[r['arms'][m] for r in rows]
        stats[m]=dict(n=len(cases),mean_tokens=sum(x['tokens'] for x in cases)/len(cases),
            changed_prompts=sum(x['key']!=r['arms']['full_links']['key'] for x,r in zip(cases,rows)),
            changed_memory_identity=sum(x['note']!=r['arms']['full_links']['note'] for x,r in zip(cases,rows)),
            changed_raw_sets=sum(set(x['selected'])!=set(r['arms']['full_links']['selected']) for x,r in zip(cases,rows)))
        for k in ('official','strict'):
            stats[m][k]=dict(correct=sum(r[k] is True for r in cases),invalid=sum(r[k] is None for r in cases),
                                full_minus_arm=prior.compare(rows,'full_links',m,k))
    return stats


def main():
    start=perf_counter()
    assert all((OUT/(s+'.exit')).read_text().strip()=='0' for s in ('retrieve','answer','judge'))
    assert digest(OUT/'ablate.py')==digest(Path(ablate.__file__))
    assert digest(OUT/'recheck.py')==digest(Path(recheck.__file__))
    base,prior_cost=prior.audit()
    values={}
    costs={}
    for ns in ablate.trial.CORPORA:
        rows,answers,verdict,costs[ns]=inspect(ns)
        for r in rows:
            scores={}
            for m,a in r['arms'].items():
                resp=answers[a['key']]
                scores[m]=dict(**a,answer=resp['text'],finish=resp['finish'],**verdict[a['key']])
            values[ns,r['id']]=scores
    scored=[]
    for case in base:
        arms=values[case['show'],case['id']]
        for m,baseline in [('static','static'),('full_links','rerank_only')]:
            for k in ('answer','key','official','strict','selected','tokens','note'):
                assert arms[m][k]==case['arms'][baseline][k]
        scored.append(dict(case,arms=arms))
    assert len(scored)==121
    flat=[dict(**{k:v for k,v in r.items() if k!='arms'},arm=m,**a) for r in scored for m,a in r['arms'].items()]
    save(OUT/'comparison.csv',csv_bytes(flat))
    report=dict(recorded=now(),status='complete post-hoc, same tested prompts',parent=digest(prior.SUMMARY),
       protocol=read(OUT/'plan.json'),metrics=summarize(scored),by_show={ns:summarize([r for r in scored if r['show']==ns])
               for ns in ablate.trial.CORPORA},cost=costs,api_cny=0,model_api_calls=0,
       total={k:sum(costs[ns][group][k] for group in ('reader','judge') for ns in costs)
              for k in ('requests','input_tokens','output_tokens')},
       limitations=['Initial audit requested the wrong hash field. Read engine from the original plan, '
                    'verified directly against both local and remote code before scoring. No re-generation.',
                    'Same held-out shows inspected after primary score; exploratory only. Same source pool, '
         'token cap and note count. Packing can differ if note lengths differ. No extra promoted turns. '
         'No-pairs suppresses pair reinforcement between neighbors, retaining shared-source corroboration. '
         'Direct-links uses the current seeds with no cross-event reinforcement. Same original models and labels. '
         'Reused answers and judgments require the exact same test ID and model messages.'],
       verification_seconds=perf_counter()-start,script=digest(Path(__file__)),
       artifacts={f.relative_to(ROOT).as_posix():digest(f) for f in sorted(OUT.rglob('*')) if f.is_file()})
    if EXP.exists():
        for k in ('recorded','verification_seconds'):
            report[k]=read(EXP)[k]
    save(EXP,(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
    for k,r in report['metrics'].items():
        print(k,r['changed_prompts'],r['changed_memory_identity'],r['changed_raw_sets'],
              r['official']['correct'],r['strict']['correct'],r['official']['full_minus_arm'])
    print(report['total'],digest(EXP))


if __name__=='__main__':
    assert __debug__
    main()

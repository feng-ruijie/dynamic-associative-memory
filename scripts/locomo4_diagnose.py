"""Diagnose score definition, sample weights and evidence anchors on saved first outputs."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import runpy
from statistics import mean, median
import sys
from time import perf_counter
from types import SimpleNamespace

from associative_memory.cli import ROOT, read_json, write_json
from associative_memory.usage_data import digest


def main(base):
    start=perf_counter()
    original=ROOT/'data/locomo/locomo10.json'
    scorer=ROOT/'.local/baselines/locomo_evaluation.py'
    assert digest(original)==read_json(base/'cohort.json')['source_sha256']
    assert digest(scorer)=='8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd'
    sys.path.append(str(ROOT/'.local/amem_env/Lib/site-packages'))
    sys.modules.setdefault('bert_score',SimpleNamespace(score=None))
    ev=runpy.run_path(str(scorer))
    raw={x['sample_id']:x for x in read_json(original)}
    distribution=Counter(q['category'] for s in raw.values() for q in s['qa'] if q['category']!=5)
    d=base/'first/lightmem'
    qs=read_json(d/'scores.json')['questions']
    judgments=base/'first/self_judge/result.json'
    if judgments.exists():
        judge=read_json(judgments)['rows']
    else:
        judge=None
    values,_,_=ev['eval_question_answering']([dict(answer=q['reference'],category=q['category'],
                                                  prediction=q['prediction']) for q in qs])
    banks={}
    sources={}
    rows=[]
    for ns in sorted({q['ns'] for q in qs}):
        turns={t['dia_id']:t for seq in raw[ns]['conversation'].values() if isinstance(seq,list) for t in seq}
        bank=read_json(d/(ns+'-post.json'))
        assert all(x['speaker_name']==turns[x['anchor_dia_id']]['speaker'] for x in bank.values())
        banks[ns]=bank
        sources[ns]=turns
    for i,(q,loco) in enumerate(zip(qs,values,strict=True)):
        ns=q['ns']
        gold=raw[ns]['qa'][q['index']]
        assert q['question']==gold['question'] and q['reference']==gold['answer']
        ids=set(gold.get('evidence',[]))
        valid=bool(ids) and ids<=sources[ns].keys()
        anchors=[e['payload']['anchor_dia_id'] for e in q['evidence']]
        assert len(anchors)==60 and all(banks[ns][e['id']]['memory']==e['payload']['memory']
                                     and e['payload']['memory'] in q['messages'][0]['content'] for e in q['evidence'])
        available={v['anchor_dia_id'] for v in banks[ns].values()}
        def recall(s):
            return len(ids.intersection(s))/len(ids) if valid else None
        fields={key:q[key] for key in ('ns','index','category','question','reference','prediction')}
        rows.append(dict(**fields,amem=q['metrics']['f1'],locomo=float(loco),valid=valid,
                         reference_words=len(str(q['reference']).split()),answer_words=len(q['prediction'].split()),
                         sources=sorted(ids),hit_anchors=sorted(ids.intersection(anchors)),
                         bank=recall(available),top10=recall(anchors[:10]),top60=recall(anchors),
                         unique_anchors=len(set(anchors))))
        if judge is not None:
            j=judge[i]
            assert j['ns']==ns and j['index']==q['index'] and j['position']==i
            rows[-1]['self_judge']=j['label']
    def stats(part):
        if not part:
            return dict(n=0)
        keys=['amem','locomo']+(['self_judge'] if judge else [])
        return dict(n=len(part),**{k:100*mean(r[k] for r in part) for k in keys},
                    zero=sum(r['amem']==0 for r in part),median_reference_words=median(r['reference_words'] for r in part),
                    median_answer_words=median(r['answer_words'] for r in part))
    good=[r for r in rows if r['valid']]
    cats={k:stats([r for r in rows if r['category']==k]) for k in distribution}
    weighted={key:sum(n*cats[k][key] for k,n in distribution.items())/sum(distribution.values())
              for key in ('amem','locomo')}
    report=dict(recorded=datetime.now().astimezone().isoformat(),scope='Diagnostic, fixed answers, no model inference. '
                'Weights replace only category shares, not questions, dialogue coverage or within-category selection. '
                'Anchor IDs trace the source of a fact, not preservation of every detail. Exclude malformed and empty IDs. '
                'Self-judge, where present, uses LightMem prompts and same BF16 model as answerer. No score edits.',
                status='complete',all=stats(rows),full_1_4_counts=dict(distribution),categories=cats,
                reweighted_only=weighted,valid_anchor_labels=len(good),
                anchor_recall_pct={k:100*mean(r[k] for r in good) for k in ('bank','top10','top60')},
                anchor_support={label:stats([r for r in good if rule(r)]) for label,rule in [
                    ('missing_before_retrieval',lambda r:r['bank']<1),
                    ('lost_during_ranking',lambda r:r['bank']==1 and r['top60']<1),
                    ('all_retrieved',lambda r:r['top60']==1)]},
                unique_anchors_mean=mean(r['unique_anchors'] for r in rows),
                over_six_words=sum(r['answer_words']>6 for r in rows),seconds=perf_counter()-start)
    out=base/'first'/('diagnostic-with-judge' if judge else 'diagnostic')
    out.mkdir(exist_ok=False)
    write_json(out/'review.json',rows)
    inputs=[original,scorer,Path(__file__),d/'scores.json',out/'review.json',*d.glob('*-post.json')]
    if judge:
        inputs.append(judgments)
    report['sha256']={p.resolve().relative_to(ROOT).as_posix():digest(p) for p in inputs}
    write_json(out/'summary.json',report)
    print({k:v for k,v in report.items() if k not in ('scope','sha256')})


if __name__=='__main__':
    main(Path(sys.argv[1]))

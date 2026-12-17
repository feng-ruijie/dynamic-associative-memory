"""Read the sealed SCNet retrieval artifacts, verify them and then join held-out sources."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import sys

if __package__:
    from . import locomo_feedback as run
else:
    import locomo_feedback as run


def verify(out):
    assert (out/'pipeline.exit').read_text().strip() == '0'
    plan = run.read(out/'plan.json')
    sealed = run.read(out/'sealed.json')
    fit = run.frozen(out)
    assert run.digest(out/'frozen.json') == sealed['frozen']
    assert plan['registered'] < run.read(out/'frozen.json')['time'] < sealed['time']
    assert set(sealed['files']) == {ns+'.json' for ns in fit}
    assert all(run.digest(out/f) == h for f,h in sealed['files'].items())
    assert all(run.digest(run.ROOT/f) == h for f,h in plan['dependencies'].items())
    train, test, previous = run.inputs()
    assert plan['original'] == previous and plan['dataset'] == run.DATA
    assert plan['tokenizer'] == run.tokenizer_fingerprint()
    assert plan['budgets'] == list(run.BUDGETS)
    assert plan['primary'] + plan['extra'] == list(run.ARMS)
    # Recompute all edges without using the stored edges as inputs.
    # Training events carry immutable tuples. Compare their serialized JSON arrays.
    rebuilt = json.loads(json.dumps(run.fit(train), allow_nan=False))
    for ns, obj in fit.items():
        assert all(rebuilt[ns][k] == v for k,v in obj.items() if k != 'edge_seconds')
    prior = run.OLD/'retrieval.json'
    assert run.digest(prior) == '496c4ed8cc7fac0a1dac520b805b4a3bc9af2b497ad867297fd275bd54f92fcd'
    expected = {run.key(q):q['arms'] for q in run.read(prior)}
    seen, questions = set(), {run.key(q):q['question'] for q in test}
    verified = dict(selections=0, distinct_texts=0, matched_2000=0, worker_seconds={})
    rows = []
    for ns, obj in fit.items():
        data = run.read(out/(ns+'.json'))
        assert data['frozen'] == sealed['frozen'] and data['finished'] < sealed['time']
        verified['worker_seconds'][ns] = data['seconds']
        used = set()
        with run.trial.scenario(run.OLD,ns,'test') as (db, _, cfg):
            notes = {n['memory_id']:n for n in db.list_nodes(ns)}
            raw = {s['interaction_id']:s for s in db.list_raw(ns)}
            lengths = {h:run.count_tokens(text,plan['tokenizer']) for h,text in data['contexts'].items()}
            for h, text in data['contexts'].items():
                assert sha256(text.encode()).hexdigest() == h and len(text.encode()) <= cfg.budget_bytes
            for q in data['rows']:
                k = run.key(q)
                assert q['ns'] == ns and k not in seen and questions[k] == q['question']
                seen.add(k)
                assert set(q['arms']) == set(map(str, run.BUDGETS))
                for b, arms in q['arms'].items():
                    assert set(arms) == set(run.ARMS)
                    for name,a in arms.items():
                        verified['selections'] += 1
                        h = a['context_hash']
                        used.add(h)
                        assert lengths[h] == a['context_tokens'] <= int(b)
                        mids = a['selected_ids']
                        assert len(mids) == len(set(mids)) <= cfg.max_selected_nodes
                        text, ids = run.retrieval.build_context([notes[m] for m in mids], raw, layout=cfg.evidence_layout)
                        assert data['contexts'][h] == text and a['source_ids'] == ids
                        if b == '2000' and name in ('bare','static','shown','cited','combined'):
                            assert expected[k][name] == dict(**a,context=text)
                            verified['matched_2000'] += 1
                rows.append(q)
        assert used == data['contexts'].keys()
        verified['distinct_texts'] += len(used)
    assert seen == questions.keys() and len(rows) == sealed['queries'] == 96
    assert verified['selections'] == sealed['selections'] == 96*len(run.ARMS)*len(run.BUDGETS)
    assert verified['matched_2000'] == 480
    return rows, fit, verified


def coverage(query, fit, gold, arms):
    """Count reachable missing targets post hoc. No query labels enter edge construction."""
    lookup = fit['source_map']
    targets = {s:lookup[s] for s in gold if s not in arms['bare']['source_ids']}
    seeds = set(query['seeds'])
    previous = [set(r['gold']) for r in fit['records']]
    happened = {m for e in previous for m in e}
    paired = {m for e in previous if len(e)>1 for m in e}
    reachable = {m for e in previous for m in e if (e-{m}) & seeds}
    propagated = set(query['gold_usage_paths'])
    assert propagated <= reachable <= paired <= happened
    flags = {}
    for s, m in targets.items():
        flags[s] = dict(history=m in happened, multi=m in paired, seed=m in reachable,
                        propagated=m in propagated, added=s in arms['gold']['source_ids'])
    return flags


def score_once(q, item, fit, b):
    arms = q['arms'][str(b)]
    gold = set(run.evidence_ids(item, fit['source_map']))
    metrics = {}
    for name, a in arms.items():
        found = gold & set(a['source_ids'])
        metrics[name] = dict(recall=len(found)/len(gold) if gold else None,
                             complete=int(found==gold) if gold else None,
                             tokens=a['context_tokens'], hash=a['context_hash'], sources=a['source_ids'])
    return dict(ns=q['ns'], index=q['index'], question=q['question'], category=item['category'],
                gold=sorted(gold), annotation=item.get('evidence',[]), valid=bool(gold), budget=b,
                reach=coverage(q, fit, gold, arms), arms=metrics)


def contrast(rows, method, base):
    pairs = [(r['arms'][method],r['arms'][base]) for r in rows]
    def delta(k):
        values = [a[k]-b[k] for a,b in pairs if a[k] is not None]
        return dict(points=100*mean(values), better=sum(d>0 for d in values),
                    worse=sum(d<0 for d in values), tied=values.count(0))
    return dict(recall=delta('recall'), complete=delta('complete'),
                changed=sum(x['hash']!=y['hash'] for x,y in pairs))


def stats(rows):
    valid = [r for r in rows if r['valid']]
    table = {}
    for name in run.ARMS:
        group = [r['arms'][name] for r in valid]
        tokens = [r['arms'][name]['tokens'] for r in rows]
        table[name] = dict(recall=100*mean(a['recall'] for a in group),
                           complete=sum(a['complete'] for a in group),
                           tokens=sum(tokens), mean_tokens=mean(tokens), max_tokens=max(tokens),
                           vs_bare=contrast(rows,name,'bare'))
    compare = [('gold','static'),('gold','cited'),('gold','gold_seen'),('gold','shuffled_gold'),
               ('static_gold','static'),('gold_combined','combined'),('gold_combined','gold_direct'),
               ('gold_pair','cited')]
    contrasts = {a+'_vs_'+b:contrast(rows,a,b) for a,b in compare}
    miss = sum(len(r['reach']) for r in valid)
    paths = {}
    for channel in ('history','multi','seed','propagated','added'):
        counts = [sum(x[channel] for x in r['reach'].values()) for r in valid]
        paths[channel] = dict(sources=sum(counts), questions=sum(c>0 for c in counts),
                              gross_points=100*mean(n/len(r['gold']) for n,r in zip(counts,valid,strict=True)))
    return dict(n=len(rows), valid=len(valid), missing=miss, reach=paths, arms=table, contrasts=contrasts)


def evaluate(out):
    started = perf_counter()
    rows, trained, checks = verify(out)
    target = {run.key(q) for q in rows}
    dataset = {(s['sample_id'],i):item for s in run.read(run.SOURCE) for i,item in enumerate(s['qa'])
               if (s['sample_id'],i) in target}
    assert all(dataset[run.key(q)]['question'] == q['question'] for q in rows)
    scored = [score_once(q,dataset[run.key(q)],trained[q['ns']],b) for b in run.BUDGETS for q in rows]
    support = {}
    for ns, group in trained.items():
        fields = ('shown','cited','gold_seen','gold')
        records = group['records']
        counts = {k:dict(events=sum(bool(r[k]) for r in records), multi=sum(len(r[k])>1 for r in records),
                         sources=sum(len(r[k]) for r in records), unique=len({s for r in records for s in r[k]}),
                         edges=group['counts'][k]) for k in fields}
        support[ns] = dict(counts=counts, valid=sum(r['valid'] for r in records), rewiring=group['rewiring'],
                           edge_seconds=group['edge_seconds'],config=group['config'])
    overall = {str(b):stats([r for r in scored if r['budget']==b]) for b in run.BUDGETS}
    by_dialogue = {ns:{str(b):stats([r for r in scored if r['ns']==ns and r['budget']==b])
                       for b in run.BUDGETS} for ns in trained}
    summary = dict(status='complete retrieval study', checks=checks, support=support,
                   overall=overall, by_dialogue=by_dialogue, scoring_engine=run.digest(Path(__file__)),
                   metric='Valid original source IDs only. Macro recall in percent. Complete counts all IDs found. '
                          'Token totals and changes use all questions. Gross reach is post hoc, assumes all missing '
                          'targets in a channel can be recovered without losing anything, and excludes incidental repacking.',
                   sealed=run.digest(out/'sealed.json'))
    return summary, scored, perf_counter()-started


if __name__=='__main__':
    assert __debug__
    directory = Path(sys.argv[1]).resolve()
    print(run.now(),'verify and score',flush=True)
    summary, cases, elapsed = evaluate(directory)
    run.save(directory/'cases.json',cases)
    run.save(directory/'results.json',dict(**summary,seconds=elapsed,recorded=run.now(),
                                          cases=run.digest(directory/'cases.json')))
    for b, group in summary['overall'].items():
        print(b, group['valid'], group['missing'], flush=True)
        for name, v in group['arms'].items():
            d = v['vs_bare']['recall']
            print(name, round(v['recall'],3), v['complete'], d['better'], d['worse'], flush=True)
    print(run.now(),'done',flush=True)

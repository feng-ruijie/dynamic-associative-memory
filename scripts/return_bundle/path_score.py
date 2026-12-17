"""Account for whole-chain, per-hop and downstream argument errors separately."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from .fit import now,read,save,sha,receipt
from .paths import OUT,values,mp,ROLES
from scripts.return_study.grade import read_answers,parse,exact,compare


def main():
    begin = perf_counter()
    results,elapsed = read_answers(OUT)
    setup = read(OUT/'setup.json')
    assert setup['engine']==sha(Path(mp.__file__)) and setup['posterior']==sha(Path(mp.episode_change.__file__))
    evidence = read(OUT/'evidence.json')
    jobs = {(j['key'],j['method']):j['job'] for j in evidence}
    assert set(jobs.values())==set(results)
    labels = read(OUT/'labels.json')
    decisions = read(OUT/'forecasts.json')
    inputs = read(OUT/'input.json')
    arms = setup['arms']
    rows = []
    for label,input_row,fore in zip(labels,inputs,decisions,strict=True):
        assert label['key']==input_row['key']==fore['key']
        row = dict(label,metrics={})
        for arm in arms:
            pick = fore['results'][arm]
            selected = pick['selected']
            aligned = values(input_row['inputs'],selected,label['override'])
            key = jobs[label['key'],arm]
            answer = results[key]
            parsed = parse(answer['output'])
            complete = answer['finish']=='eos'
            valid = complete and exact(parsed,label['truth'])
            right = selected==label['ids']
            hit = [selected[k]==label['ids'][k] for k in ROLES]
            row['metrics'][arm]=dict(job=key,retrieved=right,first=hit[0],first_two=hit[0] and hit[1],
                last=hit[-1],plan=valid,faithful=complete and exact(parsed,aligned),
                wrong_after_retrieval=right and not valid,chance=not right and valid,
                tie=abs(pick['path']['weight']-pick['path']['runner_up'])<1.e-10,
                invalid=parsed is None,cap=not complete,input_tokens=answer['input_tokens'],
                output_tokens=answer['output_tokens'])
        rows.append(row)
    save(OUT/'scored.json',rows)
    summaries = {}
    for condition in ('all',*setup['scenarios']):
        subset = [r for r in rows if condition=='all' or r['scenario']==condition]
        summary = {}
        for arm in arms:
            pairs = defaultdict(list)
            for r in subset:
                pairs[r['pair']].append(r['metrics'][arm])
            assert all(len(p)==2 for p in pairs.values())
            m = {k:sum(r['metrics'][arm][k] for r in subset)
                 for k in subset[0]['metrics'][arm] if k!='job'}
            for metric in ('retrieved','plan'):
                m['both_'+metric]=sum(all(row[metric] for row in pair) for pair in pairs.values())
            summary[arm]=m
        block = dict(n=len(subset),arms=summary)
        if condition=='all':
            for metric in ('retrieved','plan'):
                block[metric+'_delta'] = {arm:compare([r['metrics']['adaptive'][metric] for r in subset],
                     [r['metrics'][arm][metric] for r in subset],subset) for arm in arms if arm!='adaptive'}
        summaries[condition] = block
        print(condition,len(subset),*(str(summary[k]['retrieved'])+'/'+str(summary[k]['plan']) for k in arms))
    print(arms)
    receipt(OUT/'results.json',dict(done=now(),seconds=perf_counter()-begin,
        script=sha(Path(__file__)),results=summaries,decode_seconds=elapsed,verification=sha(OUT/'scored.json'),
        model=read(OUT/'environment-0.json'),cost=read(OUT/'finished.json')))


if __name__=='__main__':
    assert __debug__
    main()

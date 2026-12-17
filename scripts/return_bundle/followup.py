"""Keep the new reader control separate and aggregate costs only."""
from pathlib import Path
from time import perf_counter
from scripts.return_study.grade import parse,exact,read_answers,compare
from .matched_path import DEST,OUT
from .fit import RUN,ROOT,EXP,read,save,sha,now,receipt
from .overview import collect, DEST as COSTS

REPORT = EXP/'return-matched-path-20261215.json'


def main():
    t = perf_counter()
    answers,_ = read_answers(DEST)
    old,_ = read_answers(OUT)
    idx = {r['key']:r['job'] for r in read(DEST/'evidence.json')}
    original = {r['key']:r['job'] for r in read(OUT/'evidence.json') if r['method']=='decay'}
    first = {row['key']:row['user'] for row in read(OUT/'jobs.json')['tasks']}
    new = {row['key']:row['user'] for row in read(DEST/'jobs.json')['tasks']}
    assert len(idx)==len(original)==len(answers)==384
    assert read(OUT/'jobs.json')['system']==read(DEST/'jobs.json')['system']
    assert all(read(OUT/'lock.json')[k]==read(DEST/'lock.json')[k] for k in (
        'batch','reader','model','max_new_tokens','context','truncation','dtype','enable_thinking','do_sample'))
    rows = []
    for item in read(OUT/'scored.json'):
        key = item['key']
        pred = answers[idx[key]]
        parsed = parse(pred['output'])
        same = new[idx[key]]==first[original[key]]
        rows.append(dict(key=key,job=idx[key],domain=item['domain'],scenario=item['scenario'],
                    plan=pred['finish']=='eos' and exact(parsed,item['truth']),invalid=parsed is None,
                    adaptive=item['metrics']['adaptive']['plan'],same_input=same,
                    same_answer=pred['output']==old[original[key]]['output']))
    save(DEST/'scored.json',rows)
    results = {}
    for category in ['all',*read(OUT/'setup.json')['scenarios']]:
        selected = [r for r in rows if category=='all' or r['scenario']==category]
        results[category]=dict(n=len(selected),matched=sum(r['plan'] for r in selected),
           adaptive=sum(r['adaptive'] for r in selected),invalid=sum(r['invalid'] for r in selected),
           unchanged=sum(r['same_input'] for r in selected),
           different_answers_same_input=sum(r['same_input'] and not r['same_answer'] for r in selected),
           paired=compare([r['adaptive'] for r in selected],[r['plan'] for r in selected],selected))
    receipt(DEST/'results.json',dict(done=now(),seconds=perf_counter()-t,script=sha(Path(__file__)),
            results=results,score=sha(DEST/'scored.json'),cost=read(DEST/'finished.json')))
    costs = read(COSTS)
    extra = collect(DEST)
    totals = {k:costs['total'][k]+extra[k] for k in ('calls','batches','input_tokens','output_tokens','caps',
        'generation_seconds','inference_seconds','design_seconds','oom_splits','paid_api_cny')}
    totals.update(model_tokens=totals['input_tokens']+totals['output_tokens'],
            max_output=max(extra['max_output'],costs['total']['max_output']),
            max_input=max(extra['max_input'],costs['total']['max_input']),
            aggregate_tps=totals['output_tokens']/totals['generation_seconds'])
    files = list(DEST.glob('*.*'))+[Path(__file__),COSTS,OUT/'scored.json',
        Path(__file__).with_name('matched_path.py'),Path(__file__).with_name('confirmation.py'),
        Path(__file__).with_name('overview.py'),Path(__file__).with_name('build.py')]
    save(REPORT,dict(status='complete',recorded=read(REPORT)['recorded'] if REPORT.exists() else now(),
        raw=DEST.relative_to(ROOT).as_posix(),reader=read(DEST/'results.json'),retrieval=read(DEST/'summary.json'),
        extra_cost=extra,total_including_extra_arm=totals,
        note='Follow-up, not pre-registered first-round evidence. Full matched control with independent '
             'raw answers, all original methods retained. Same 384 requests, not an additional test cohort. '
             'Aggregate cost adds generation only, not extra independent questions. Machine rental not included.',
        artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}))
    print(sha(REPORT),results['all'],totals)


if __name__=='__main__':
    assert __debug__
    main()

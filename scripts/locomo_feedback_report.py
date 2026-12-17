"""Verify the remote run on local snapshots. Never overwrite an existing report."""
import csv
import io
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

from . import locomo_feedback as run
from . import locomo_feedback_score as scoring

OUT = run.ROOT/'runs/locomo-feedback-20261214'
EXP = run.ROOT/'benchmarks/reproduction/experiments'
SNAPSHOT = EXP/(OUT.name+'.json')


def review(cases):
    f = io.StringIO(newline='')
    writer = csv.writer(f)
    writer.writerow(('dialogue','index','type','question','valid','budget','method','tokens',
                     'recall','complete','gold','sources','added_gold_vs_bare','removed_gold_vs_bare','sha256'))
    for r in cases:
        gold = set(r['gold'])
        base = set(r['arms']['bare']['sources'])
        text = r['question']
        if text.startswith(('=', '+', '-', '@')):
            text = "'"+text
        for name,a in r['arms'].items():
            chosen = set(a['sources'])
            writer.writerow((r['ns'],r['index'],r['category'],text,r['valid'],r['budget'],name,a['tokens'],
                             a['recall'],a['complete'],' '.join(r['gold']),' '.join(a['sources']),
                             ' '.join(sorted((chosen-base)&gold)), ' '.join(sorted((base-chosen)&gold)), a['hash']))
    return f.getvalue().encode('utf-8-sig')


def summarize():
    assert __debug__
    start = perf_counter()
    assert run.digest(OUT/'raw.tar.xz')=='ab482fa0e67c885dc6facf6ad5f9462ebb0453f12dfb6bae8048fa22ba3ed0db'
    assert run.digest(OUT/'paths.json')=='daf7779dbd74e2586dfc45b4794ee04e87ecea0b8410a1873450050482e34dbe'
    assert (OUT/'score.exit').read_text().strip()=='0'
    rebuilt, cases, _ = scoring.evaluate(OUT)
    result = run.read(OUT/'results.json')
    assert all(result[k]==v for k,v in rebuilt.items())
    assert result['cases']==run.digest(OUT/'cases.json') and run.read(OUT/'cases.json')==cases
    audit = run.read(OUT/'paths.json')
    assert audit['source']==result['cases'] and audit['script']==run.digest(Path(__file__).with_name('locomo_feedback_paths.py'))
    expected = {(r['ns'],r['index'],s) for r in cases for s,t in r['reach'].items() if t['seed']}
    for method in ('gold','bare'):
        assert expected=={(a['ns'],a['index'],a['source']) for a in audit['rows'] if a['method']==method}
    reviewfile = OUT/'review.csv'
    if not reviewfile.exists() and not SNAPSHOT.exists():
        reviewfile.write_bytes(review(cases))
    assert reviewfile.read_bytes()==review(cases)
    old = EXP/'locomo-cocitation-4b-20261213.json'
    assert run.digest(old)=='b7161e9a2bd3e92d7f7d5251341cb977df719ae1d742d89970fc23b7fd8c7234'
    prior = run.read(old)
    lock = run.read(OUT/'frozen.json')
    seal = run.read(OUT/'sealed.json')
    plan = run.read(OUT/'plan.json')
    fit = run.read(OUT/'fit.json')
    def histogram(vals):
        return {str(k):n for k,n in sorted(Counter(vals).items())}
    combined = {m:{k:sum(v['counts'][m][k] for v in result['support'].values()) for k in
                   ('events','multi','sources','unique','edges')} for m in ('gold','gold_seen','shown','cited')}
    repeats = {m:histogram(e['coactivation_count'] for t in fit.values() for e in t['edges'][m])
               for m in ('gold','gold_seen')}
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    source = [Path(__file__).with_name(f) for f in
              ('locomo_feedback.py','locomo_feedback_score.py','locomo_feedback_paths.py','locomo_feedback_report.py')]
    source.append(run.ROOT/'tests/test_locomo_feedback.py')
    stamp = lambda s:datetime.fromisoformat(s)
    report = dict(**result, plan=plan, fit=lock, seal=seal, total_training=combined, activation_histogram=repeats,
        sources_per_training_prompt=histogram(len(e['gold']) for t in fit.values() for e in t['records']),
        server=dict(registration_to_seal_seconds=(stamp(seal['time'])-stamp(plan['registered'])).total_seconds(),
                    registration_to_result_seconds=(stamp(result['recorded'])-stamp(plan['registered'])).total_seconds(),
                    elapsed_includes_scoring_setup_and_failed_initial_audit=True),
        posthoc_rank_trace=audit, original_overlap=prior['overlap'],
        historical_cost_only=dict(original_build=prior['build'],original_support=prior['usage']['support']),
        limitations=['Historical questions already studied, same dialogues. Only the 108 support prompts supplied '
                     'feedback; unlike a deployed system, the full oracle sees every annotated training source.',
                     'Fixed support exposures at 2000 tokens. Budgets refer to retrieval at evaluation. No new answer '
                     'generation, F1 or semantic grading. Source recall is not answer accuracy.',
                     'The original gold propagator uses the same weight increments as the model and co-display arms. '
                     'It is a feedback intervention, not a mathematical upper bound on learned retrieval.',
                     'No repeated full-gold pair in the 108 prompts. The graph shuffle preserves degree but can only '
                     'rewire part of the graph. Questions within one dialogue are correlated.'],
        anomalies=['First verification stopped before scoring due to tuple versus JSON list equality. Serialized '
                   'both sides consistently, preserved initial-score.log, code and exit 1. No new retrieval.',
                   'First post-hoc rank trace referenced id instead of memory_id in the skipped-record diagnostic. '
                   'Corrected field and replayed the identical affected query only for rank inspection, verified '
                   'both pre-existing 2000-token hashes, no change to predictions or scoring.'],
        artifacts={p.relative_to(run.ROOT).as_posix():run.digest(p) for p in files},
        source_code={p.relative_to(run.ROOT).as_posix():run.digest(p) for p in source},
        offline_check_seconds=perf_counter()-start,offline_verified=datetime.now().astimezone().isoformat())
    if SNAPSHOT.exists():
        saved=run.read(SNAPSHOT)
        for k in ('offline_verified','offline_check_seconds'):
            report[k]=saved[k]
        assert saved==report
    else:
        with SNAPSHOT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write('\n')
    print('Verified remote scores, evidence and all arms:',result['checks'])
    print('Source counts:',combined,'Pair frequencies:',repeats)
    print(SNAPSHOT.name,run.digest(SNAPSHOT))


if __name__=='__main__':
    summarize()

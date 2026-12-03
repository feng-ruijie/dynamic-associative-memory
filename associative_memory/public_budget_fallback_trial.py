"""Replay short-first answering with explicit, observable fallback triggers."""
import argparse
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .model_cache import ROOT
from .usage_data import digest


ARMS = ('full', 'short', 'fallback_on_refusal', 'fallback_on_refusal_or_no_citation')
SAMPLES = ('answer_budget_conv26', 'answer_budget_conv49')


def policy(row, arm):
    if arm=='full':
        return 'original', ['original']
    short = row['lower']
    retry = arm=='fallback_on_refusal' and short['refusal']
    retry |= arm=='fallback_on_refusal_or_no_citation' and (short['refusal'] or not short['citation'])
    return ('original',['lower','original']) if retry else ('lower',['lower'])


def measure(cases):
    outcomes = []
    for row in cases:
        variants = {}
        for arm in ARMS:
            choice,calls = policy(row,arm)
            actual = row[choice]
            variants[arm] = dict(answer=actual['answer'],f1=actual['f1'],refusal=actual['refusal'],
                calls=len(calls), selected=choice, input_tokens=sum(row[a]['prompt_tokens'] for a in calls),
                output_tokens=sum(row[a]['answer_tokens'] for a in calls), receipts=[row[a]['receipt'] for a in calls])
        outcomes.append(dict(index=row['index'],question=row['question'],arms=variants))
    stats = {}
    for arm in ARMS:
        selected = [r['arms'][arm] for r in outcomes]
        improvements = [r['arms'][arm]['f1']-r['arms']['full']['f1'] for r in outcomes]
        stats[arm] = dict(n=len(selected),f1=100*mean(r['f1'] for r in selected),
                          refusals=sum(r['refusal'] for r in selected),model_calls=sum(r['calls'] for r in selected),
                          mean_input_tokens=mean(r['input_tokens'] for r in selected),
                          mean_output_tokens=mean(r['output_tokens'] for r in selected),
                          mean_combined_tokens=mean(r['input_tokens']+r['output_tokens'] for r in selected),
                          delta_vs_full=100*mean(improvements),improved_vs_full=sum(v>0 for v in improvements),
                          worse_vs_full=sum(v<0 for v in improvements))
    return stats,outcomes


def experiment(root, out):
    sources = [root/s/'scores.json' for s in SAMPLES]
    plan = dict(data_sha256={f.parent.name:digest(f) for f in sources},code_sha256=digest(Path(__file__)),
                arms=list(ARMS),hypothesis='Retry with the longer context when the short answer refuses or '
                                          'has no source citation. Count tokens from both responses.',
                primary='Paired answer F1 and mean input plus output tokens, including retries.',
                scope='Replay existing generations on previously evaluated answerable samples. '
                      'Citation presence is a trigger, not proof that an answer is supported.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The fallback protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    results = {}
    for source in sources:
        prior = read_json(source)
        rows = prior['cases']
        spec = prior['protocol']
        if (len(rows)!=32 or {r['index'] for r in rows}!=set(spec['questions'])
                or spec['lower_budget']!=1024 or spec['baseline_budget']!=2000):
            raise ValueError('Expected the complete, recorded budget experiment')
        stats,cases = measure(rows)
        results[spec['namespace']] = dict(summary=stats,cases=cases)
        print(spec['namespace'],{k:(round(v['f1'],2),round(v['mean_combined_tokens']),v['model_calls'])
                                 for k,v in stats.items()},flush=True)
    write_json(out/'scores.json',dict(protocol=plan,results=results,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.output)

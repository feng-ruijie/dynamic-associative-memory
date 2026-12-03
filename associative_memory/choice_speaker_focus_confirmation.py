"""Confirm the frozen speaker-focus rule on the third dialogue."""
import argparse
from pathlib import Path
from random import Random
from statistics import mean

from .choice_evidence_erasure_trial import ask
from .choice_role_binding_trial import tallies
from . import choice_speaker_focus_trial as pilot
from .cli import read_json,write_json
from .model_cache import ModelCache,ROOT
from .official_pilot import SOURCE
from .seeded_budget_trial import SEEDS
from .usage_data import digest


ARMS = ('full',*pilot.ARMS)
ORDER_SEED = 2026120139


def register(run, out, source):
    p = read_json(run/'protocol.json')
    previous = read_json(source)
    if (digest(SOURCE)!=p['source_sha256'] or previous['protocol']['code_sha256']!=digest(Path(pilot.__file__))
            or p['namespace']!='conv-42'):
        raise ValueError('The corpus, third dialogue or prior speaker-focus implementation changed')
    qa = read_json(SOURCE)[p['sample_index']]['qa']
    wanted = [i for i in p['questions'] if qa[i]['category'] in (4,5)]
    if len(wanted)!=16:
        raise ValueError('The third dialogue must have eight true candidates and eight traps')
    registration = dict(benchmark_sha256=digest(run/'protocol.json'),pilot_scores_sha256=digest(source),
                        implementation_sha256=digest(Path(__file__)),namespace=p['namespace'],questions=wanted,
                        budget=pilot.BUDGET,speaker_bonus=pilot.SPEAKER_BONUS,seeds=list(SEEDS),order_seed=ORDER_SEED,
                        arms=list(ARMS),primary='Reject more traps than score-only selection at 1024 tokens '
                            'while preserving its supported choices.',
                        scope='Same two decoder seeds, offered choices and reader. Focus policy sees the '
                              'question and originally retrieved notes only.')
    out.mkdir(parents=True,exist_ok=True)
    path = out/'registration.json'
    if path.exists() and read_json(path)!=registration:
        raise ValueError('The speaker-focus holdout registration changed')
    if not path.exists():
        if (run/'scores.json').exists():
            raise ValueError('The holdout answer scores were available before registration')
        write_json(path,registration)
    return registration


def confirm(run, out, source):
    registration = register(run,out,source)
    p,examples,_ = pilot.focus(run)
    if [r['case']['index'] for r in examples]!=registration['questions']:
        raise ValueError('Held-out question order differs from the preregistered sample')
    cache = ModelCache(max_calls=len(examples)*len(SEEDS)*len(ARMS),context_length=p['server_context'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('The original local models have changed')
    rng = Random(ORDER_SEED)
    rows = []
    for x in examples:
        case = x['case']
        for seed in SEEDS:
            order = list(ARMS)
            rng.shuffle(order)
            results = {}
            for arm in order:
                context = case['context'] if arm=='full' else x['representations'][arm]['text']
                results[arm]=ask(cache,case,context,p,seed)
            rows.append(dict(index=case['index'],question=case['question'],seed=seed,supported=case['supported'],
                             focus=x['focus'],responses=results,
                             **{arm:r['accepts_candidate'] for arm,r in results.items()}))
        print(f'q{case["index"]:04}: all conditions complete',flush=True)
    stats = {arm:dict(**tallies(rows,arm),mean_input_tokens=mean(r['responses'][arm]['input_tokens'] for r in rows))
             for arm in ARMS}
    preserved = all(r['speaker_focus'] for r in rows if r['supported'] and r['score_only'])
    extra = stats['speaker_focus']['rejected_traps']-stats['score_only']['rejected_traps']
    write_json(out/'scores.json',dict(registration=registration,primary_condition_met=preserved and extra>0,
                 preserved_supported_choices=preserved,extra_traps_rejected=extra,summary=stats,
                 rows=rows,calls=cache.log,cloud_calls=0))
    print(stats,'confirmed:',preserved and extra>0,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_42')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/choice_speaker_focus_conv42')
    parser.add_argument('--pilot',type=Path,default=ROOT/'runs/choice_speaker_focus/scores.json')
    parser.add_argument('--register-only',action='store_true')
    args = parser.parse_args()
    (register if args.register_only else confirm)(args.run,args.output,args.pilot)

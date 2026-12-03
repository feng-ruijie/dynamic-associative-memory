"""Test explicit person, relation and time checks within the constrained reader."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .choice_evidence_erasure_trial import request
from .choice_format_trial import RUNS, cases
from .cli import read_json, write_json
from .model_cache import ModelCache, ROOT, canonical
from .seeded_budget_trial import SEEDS
from .usage_data import digest


ROLE_CHECK = (
    ' Before choosing, match the person, event, relationship and time in the question '
    'to the conversation excerpts. When a speaker says I, that refers to the speaker. '
    'Details about a different person, relative, gift, or date do not support the offered '
    'answer. Choose the not-mentioned option when the excerpts do not support the required match.'
)


def tallies(responses, arm):
    good = [r for r in responses if r['supported']]
    traps = [r for r in responses if not r['supported']]
    hits = sum(r[arm] for r in good)
    rejections = sum(not r[arm] for r in traps)
    return dict(supported_accepted=hits,supported_n=len(good),rejected_traps=rejections,trap_n=len(traps),
                balanced_accuracy=(hits/len(good)+rejections/len(traps))/2)


def experiment(erasure, out):
    baseline = read_json(erasure)
    if baseline['protocol']['seeds']!=list(SEEDS) or len(baseline['cases'])!=32*len(SEEDS):
        raise ValueError('Expected the complete seed-matched evidence experiment')
    controls = {(r['namespace'],r['index'],r['seed']):r for r in baseline['cases']}
    groups = [cases(r) for r in RUNS]
    protocol = dict(code_sha256=digest(Path(__file__)),evidence_erasure_sha256=digest(erasure),
                    source_protocols={p['namespace']:digest(f/'protocol.json') for f,(_,p) in zip(RUNS,groups)},
                    added_instruction=ROLE_CHECK.strip(),seeds=list(SEEDS),
                    hypothesis='An explicit subject and relation check reduces trap acceptance without '
                               'discarding supported answers.',
                    primary='Paired balanced accuracy on the same 16 supported candidates and 16 traps.',
                    scope='Reuse archived constrained choices at their exact seeds. Change only the system instruction. '
                          'This diagnostic reuses both previously evaluated dialogues.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=protocol:
        raise ValueError('The role-binding protocol changed')
    if not fixed.exists():
        write_json(fixed,protocol)
    pinned = [read_json(f/'inference.json')['digests'] for f in RUNS]
    cache = ModelCache(max_calls=32*len(SEEDS),context_length=16384)
    if any(p!=cache.digests for p in pinned):
        raise ValueError('Local runtime differs from the verified benchmark')
    model = cache.digests[cache.client.model]
    output = []
    for group,p in groups:
        for case in group:
            for seed in SEEDS:
                row = controls[case['namespace'],case['index'],seed]
                reference = row['arms']['stored_evidence']
                if (row['question']!=case['question'] or row['options']!=case['order']
                        or row['originally_supported']!=case['supported']):
                    raise ValueError('The earlier choice differs from the registered sample')
                payload = request(case,case['context'],p,cache.client.model,seed)
                key = dict(backend='ollama_seeded_chat',request=payload,model_digest=model)
                if sha256(canonical(key).encode()).hexdigest()!=reference['receipt']:
                    raise ValueError('The historical baseline hash did not reproduce')
                payload['messages'][0]['content']+=ROLE_CHECK
                changed = dict(backend='ollama_seeded_chat',request=payload,model_digest=model)
                response = cache.request('choice_role_binding',changed,lambda:cache.client._request('/api/chat',payload))
                if (response.get('done') is not True or response.get('done_reason')!='stop'
                        or response.get('model')!=cache.client.model):
                    raise ValueError('The local model did not finish the role-binding choice')
                answer = json.loads(response['message']['content'])['answer']
                if answer not in case['order']:
                    raise ValueError('The constrained response was not one of the options')
                output.append(dict(namespace=case['namespace'],index=case['index'],seed=seed,question=case['question'],
                                   candidate=case['candidate'],supported=case['supported'],baseline=reference['accepts_candidate'],
                                   guide=answer==case['candidate'],baseline_answer=reference['answer'],guided_answer=answer,
                                   baseline_receipt=reference['receipt'],guided_receipt=cache.log[-1]['key']))
        print(p['namespace'],'role checks complete',flush=True)
    strata = {'all':output,**{p['namespace']:[r for r in output if r['namespace']==p['namespace']] for _,p in groups}}
    summary = {}
    for name,rows in strata.items():
        info = {arm:tallies(rows,arm) for arm in ('baseline','guide')}
        info['true_acceptances_lost'] = sum(r['supported'] and r['baseline'] and not r['guide'] for r in rows)
        info['false_acceptances_corrected'] = sum(not r['supported'] and r['baseline'] and not r['guide'] for r in rows)
        summary[name] = info
    write_json(out/'scores.json',dict(protocol=protocol,summary=summary,cases=output,calls=cache.log,cloud_calls=0))
    print(summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--erasure',type=Path,default=ROOT/'runs/choice_evidence_erasure/transitions.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.erasure,args.output)

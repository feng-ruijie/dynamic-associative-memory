"""Blind mixed positive/negative candidate verification on entirely new questions."""
from hashlib import sha256
import random
from pathlib import Path
import argparse
import json
from .attribution import verify_claim
from .official_pilot import NS,SOURCE,ROOT,FROZEN_DB,digest,read
from .model_cache import ModelCache,SemanticEncoder
from .retrieval import Retriever
from .config import Config
from .cli import write_json
from .local_smoke import object_schema,text
from .store import Store


def main(directory):
    directory.mkdir(parents=True,exist_ok=False)
    primary=read(ROOT/'runs/official_pilot_40/protocol.json')
    pool=read(SOURCE)[primary['sample_index']]['qa']
    used=set(primary['questions'])|{int(k[1:]) for k in primary['previous_questions_excluded']}
    old={pool[i]['question'].casefold().strip() for i in used}
    rng=random.Random(20261120);order=[]
    for cat in [4,5]:
        eligible=[i for i,q in enumerate(pool) if q['category']==cat and i not in used and q['question'].strip().casefold() not in old]
        order+=rng.sample(eligible,8)
    rng.shuffle(order)
    spec=dict(indices=order,split='conv-26, 8 new single-hop candidates (gold), 8 new adversarial candidates (distractors)',
              objective='Answer verification experiment. Option is supplied for both classes, category hidden, not open-ended QA F1.',
              criterion='Increase balanced accuracy and correct rejections, lose at most one of eight supported candidates compared with the initial answer.',
              seed=20261120,context_budget=2000,common_prompt=True,reader_temperature=0.5,
              verifier_temperature=0,source_sha256=digest(SOURCE),verifier_hash=digest(Path(__file__).with_name('attribution.py')))
    write_json(directory/'protocol.json',spec)
    cache=ModelCache(context_length=16384)
    with Store(FROZEN_DB) as store:
        rid=NS+'__compact_paired'
        before=store.state_hash(NS,rid);get=Retriever(store,SemanticEncoder(cache),Config(**store.get_run(rid)['config']))
        contexts={i:get.retrieve(rid,pool[i]['question']) for i in order}
        if store.state_hash(NS,rid)!=before:raise RuntimeError('Changed frozen memory')
    rows=[]
    for i in order:
        q=pool[i];expected=q['category']==4
        candidate=str(q['answer'] if expected else q['adversarial_answer'])
        context=contexts[i]
        options=[candidate,'Not mentioned in the conversation'];rng.shuffle(options)
        schema=object_schema({'answer':{'type':'string','enum':options}})
        messages=[dict(role='system',content='Choose the answer supported by the conversation. Respond in JSON.'),
                  dict(role='user',content=context['context']+'\nQuestion: '+q['question']+'\nOptions: '+json.dumps(options,ensure_ascii=False))]
        response=cache.chat(messages,schema,'candidate_choice',384,temperature=0.5)
        initial=json.loads(response['message']['content'])['answer']
        if initial not in options:raise ValueError('Invalid option')
        initial_key=cache.log[-1]['key']
        check=verify_claim(cache,q['question'],candidate,context)
        row=dict(index=i,question=q['question'],candidate=candidate,supported_label=expected,
                 initial_accepted=initial==candidate,checked_accepted=bool(check['accepted'] and initial==candidate),
                 option_order=options,context=context['context'],initial_key=initial_key,verify_key=cache.log[-1]['key'],
                 verification=check)
        rows.append(row)
        write_json(directory/f'q{i:04}.json',row)
    def metrics(key):
        return dict(supported_correct=sum(r[key] for r in rows if r['supported_label']),
                    correct_rejections=sum(not r[key] for r in rows if not r['supported_label']),
                    accuracy=sum(r[key]==r['supported_label'] for r in rows)/len(rows))
    base,checked=metrics('initial_accepted'),metrics('checked_accepted')
    passed=(checked['accuracy']>base['accuracy'] and checked['correct_rejections']>base['correct_rejections']
            and checked['supported_correct']>=base['supported_correct']-1)
    write_json(directory/'summary.json',dict(before=base,after=checked,meets_criterion=passed,
        scope='Mixed offered-candidate diagnostic; no category labels used in either prompt. Only positive initial decisions can be vetoed.',
        n=len(rows),models=cache.digests,calls=cache.log,cloud_calls=0))
    print(base,checked,'meets criterion',passed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)

"""Use verified source excerpts to isolate person and relation substitutions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .choice_evidence_erasure_trial import request
from .choice_format_trial import RUNS, cases
from .choice_role_binding_trial import ROLE_CHECK
from .cli import read_json, write_json
from .evidence import source_context
from .model_cache import ModelCache, ROOT
from .seeded_budget_trial import SEEDS
from .store import Store
from .usage_data import digest


# Each shortened context is a verbatim subset of the retrieved context.
FIXTURES = (
    dict(namespace='conv-26',index=160,focus=['D4:3'],correct_question="What was grandma's gift to Caroline?",
         verified='Caroline attributes the necklace to her grandmother.'),
    dict(namespace='conv-26',index=186,focus=['D15:28'],
         correct_question='Who is Melanie a fan of in terms of modern music?',
         verified='Melanie gives Ed Sheeran as her own modern-music example.'),
    dict(namespace='conv-49',index=159,focus=['D2:1','D2:2'],
         correct_question='Where did Evan say he took his family on a road trip in the conversation about glaciers?',
         wrong_question='Where did Sam say he took his family on a road trip in the conversation about glaciers?',
         verified='Evan reports a Jasper road trip. Sam says he has never been to Jasper.'),
    dict(namespace='conv-49',index=181,focus=['D16:10'],
         correct_question='What gift did Evan receive from a close friend?',
         verified='Evan identifies the guitar as a gift he received.'),
)
ORDER_SEED = 2026120130


def fixtures():
    originals = {}
    protocols = {}
    sources = {}
    for run in RUNS:
        group,p = cases(run)
        ns = p['namespace']
        protocols[ns]=p
        originals[ns]={r['index']:r for r in group}
        memory=run/'memory.sqlite'
        before=digest(memory)
        with Store(memory) as db:
            sources[ns]={r['interaction_id']:r for r in db.list_raw(ns)}
        if digest(memory)!=before:
            raise ValueError('Reading the source dialogue changed it')
    data = []
    for chosen in FIXTURES:
        ns,i = chosen['namespace'],chosen['index']
        old = originals[ns][i]
        if old['supported']:
            raise ValueError('The original trap is not in the comparison')
        short,ids = source_context([dict(source_ids=chosen['focus'])],sources[ns])
        if old['candidate'].casefold() not in short.casefold():
            raise ValueError('The focused source does not contain the offered answer')
        lines = old['context'].splitlines()
        if any(not any(line.startswith(f'[{sid}] ') for line in lines) for sid in ids):
            raise ValueError('A focused source was not present in the original retrieved context')
        data.append(dict(namespace=ns,index=i,fixture=chosen,base=old,protocol=protocols[ns],
                         contexts={'retrieved':old['context'],'focused':short},
                         pair={True:chosen['correct_question'],False:chosen.get('wrong_question',old['question'])}))
    return data


def run(out):
    tasks = fixtures()
    plan = dict(code_sha256=digest(Path(__file__)),fixtures=list(FIXTURES),seeds=list(SEEDS),
                conditions=['retrieved','focused'],prompts=['original','role_check'],order_seed=ORDER_SEED,
                context_sha256={f"{x['namespace']}:q{x['index']:04}":
                    {arm:sha256(v.encode()).hexdigest() for arm,v in x['contexts'].items()} for x in tasks},
                hypothesis='The matched changes in subject or relation alter the choice. Removing unrelated '
                           'passages or adding a role check may help preserve this distinction.',
                primary='Pass both choices in each pair. Accept the fact for the supported role and reject '
                        'the same offered fact when asked about the mismatched role.',
                scope='Four earlier error cases with manually verified, verbatim source turns. Selected '
                      'failure diagnostic. The road-trip pair uses the conversation event to avoid date ambiguity.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The matched question-pair plan changed')
    if not protocol.exists():
        write_json(protocol,plan)
    cache=ModelCache(max_calls=len(tasks)*len(SEEDS)*8,context_length=16384)
    pinned=[read_json(r/'inference.json')['digests'] for r in RUNS]
    if any(x!=cache.digests for x in pinned):
        raise ValueError('The local model differs from the earlier comparison')
    rng=Random(ORDER_SEED)
    rows=[]
    for task in tasks:
        for seed in SEEDS:
            work=[(context,prompt,supported) for context in ('retrieved','focused')
                  for prompt in ('original','role_check') for supported in (True,False)]
            rng.shuffle(work)
            results=[]
            for context,prompt,supported in work:
                q=task['pair'][supported]
                case=dict(task['base'],question=q)
                content=task['contexts'][context]
                payload=request(case,content,task['protocol'],cache.client.model,seed)
                if prompt=='role_check':
                    payload['messages'][0]['content']+=ROLE_CHECK
                key=dict(backend='ollama_seeded_chat',request=payload,model_digest=cache.digests[cache.client.model])
                reply=cache.request('choice_role_counterfactual',key,lambda:cache.client._request('/api/chat',payload))
                if reply.get('done') is not True or reply.get('done_reason')!='stop' or reply.get('model')!=cache.client.model:
                    raise ValueError('A constrained choice did not finish in the expected model')
                answer=json.loads(reply['message']['content'])['answer']
                if answer not in case['order']:
                    raise ValueError('The answer did not match an allowed option')
                results.append(dict(context=context,prompt=prompt,supported=supported,question=q,
                                    answer=answer,accepted=answer==case['candidate'],receipt=cache.log[-1]['key'],
                                    input_tokens=reply['prompt_eval_count']))
            rows.append(dict(namespace=task['namespace'],index=task['index'],seed=seed,candidate=task['base']['candidate'],
                             results=results))
        print(task['namespace'],f'q{task["index"]:04}',flush=True)
    summary={}
    for state in ('retrieved','focused'):
        summary[state]={}
        for prompt in ('original','role_check'):
            pairs=[[r for r in row['results'] if r['context']==state and r['prompt']==prompt] for row in rows]
            summary[state][prompt]=dict(pairs=len(pairs),
                both_correct=sum(all(r['accepted']==r['supported'] for r in pair) for pair in pairs),
                accepted_supported=sum(r['accepted'] for pair in pairs for r in pair if r['supported']),
                rejected_swapped=sum(not r['accepted'] for pair in pairs for r in pair if not r['supported']))
    write_json(out/'scores.json',dict(protocol=plan,summary=summary,cases=rows,calls=cache.log,cloud_calls=0))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)

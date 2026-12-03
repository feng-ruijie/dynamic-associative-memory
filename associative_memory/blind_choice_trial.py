"""Test candidate verification based on an independently generated answer."""
import argparse
import json
from pathlib import Path
from random import Random
import re

from .cli import read_json, write_json
from .config import Config
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import compact_ids
from .reader import SHORT_READER, is_refusal
from .retrieval import Retriever
from .store import Store
from .usage_data import digest


PILOT = ROOT/'runs/attribution_mix_16'
PUBLIC = ROOT/'runs/official_replication_49'
FRESH = ROOT/'runs/fresh_question_trial/protocol.json'
HOLDOUT_SEED = 2026112240
REFUSAL = 'Not mentioned in the conversation'
DIRECT_PROMPT = 'Choose the answer supported by the conversation. Respond in JSON.'
MATCH_PROMPT = (
    'Compare two proposed answers to the same question. Decide whether the independent answer '
    'supports the entire offered answer with the same person, event, values, and time when needed. '
    'Allow equivalent wording. Do not use outside knowledge or assume an unstated fact. Output JSON.'
)
THRESHOLDS = (0.5,0.7,1.0)
ARMS = ('direct',*[f'lexical_{t:g}' for t in THRESHOLDS],'semantic',
        *[f'gate_{t:g}' for t in THRESHOLDS],'gate_semantic')


def normalized(value):
    return ' '.join(re.findall(r'\w+',value.casefold()))


def candidate_agreement(answer, candidate):
    def words(text):
        raw = set(normalized(text).split())
        return raw-{'a','an','the'} or raw

    actual, expected = words(answer),words(candidate)
    intersection = len(actual&expected)
    if not expected or not actual:
        return 0.0,0.0
    return intersection/len(expected),2*intersection/(len(actual)+len(expected))


def choose_holdout(qa, benchmark_ids, fresh_ids):
    seen = {normalized(qa[i]['question']) for i in set(benchmark_ids)|set(fresh_ids)}
    pools = {4:[],5:[]}
    for i,q in enumerate(qa):
        cat = q['category']
        norm = normalized(q['question'])
        candidate = q.get('answer' if cat==4 else 'adversarial_answer')
        if cat in pools and norm not in seen and candidate and normalized(str(candidate))!=normalized(REFUSAL):
            pools[cat].append(i)
            seen.add(norm)
    rng = Random(HOLDOUT_SEED)
    selected = rng.sample(pools[4],12)+rng.sample(pools[5],12)
    rng.shuffle(selected)
    return selected


def candidate_contexts(run, qa, selected, cache):
    snapshot = run/'our_build.sqlite'
    checksum = read_json(run/'our_build.json')['snapshot_sha256']
    if digest(snapshot)!=checksum:
        raise ValueError('The public memory snapshot changed')
    ns = read_json(run/'protocol.json')['namespace']
    rid = ns+'__compact_paired'
    with Store(snapshot) as store:
        config = Config(**store.get_run(rid)['config'])
        if config.budget_tokens!=2000:
            raise ValueError('Expected the original public context budget')
        engine = Retriever(store,SemanticEncoder(cache),config)
        before = store.state_hash(ns,rid)
        values = {i:engine.retrieve(rid,qa[i]['question']) for i in selected}
        if store.state_hash(ns,rid)!=before or digest(snapshot)!=checksum:
            raise ValueError('Evaluation altered the frozen memory')
    return values


def evaluate_case(cache, case, context):
    q,candidate,choices = case['question'],case['candidate'],case['option_order']
    evidence,ids = context['context'],context['source_ids']
    direct_messages = [dict(role='system',content=DIRECT_PROMPT),
                       dict(role='user',content=evidence+'\nQuestion: '+q+'\nOptions: '
                             +json.dumps(choices,ensure_ascii=False))]
    direct_schema = object_schema({'answer':{'type':'string','enum':choices}})
    initial = cache.chat(direct_messages,direct_schema,'candidate_choice',384,temperature=0.5)
    first = json.loads(initial['message']['content'])['answer']
    direct_key = cache.log[-1]['key']
    if first not in choices or ('initial_key' in case and direct_key!=case['initial_key']):
        raise ValueError('The direct-choice control differed from the frozen protocol')
    accepted = first==candidate
    if 'initial_accepted' in case and accepted!=case['initial_accepted']:
        raise ValueError('The previous baseline decision did not reproduce')

    blind_messages = [dict(role='system',content=SHORT_READER),
                      dict(role='user',content=evidence+'\nQuestion: '+q)]
    blind_schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{
                                 'type':'string','enum':ids}}})
    raw = cache.chat(blind_messages,blind_schema,'blind_answer',384,temperature=0.5)
    answer = json.loads(raw['message']['content'])
    if not set(answer['source_ids'])<=set(ids):
        raise ValueError('Independent answer cited an unavailable turn')
    eligible = not is_refusal(answer['answer']) and bool(answer['source_ids'])
    coverage,f1 = candidate_agreement(answer['answer'],candidate)
    row = dict(index=case['index'], question=q, candidate=candidate, option_order=choices,
               supported_label=case['supported_label'],context_sha256=digest_text(evidence),
               blind_answer=answer,direct=accepted,direct_key=direct_key,blind_key=cache.log[-1]['key'],
               coverage=coverage,overlap_f1=f1,eligible=eligible)
    for t in THRESHOLDS:
        agree = bool(eligible and coverage==1 and f1>=t)
        row[f'lexical_{t:g}'] = agree
        row[f'gate_{t:g}'] = accepted and agree
    comparable = False
    if eligible:
        request = [dict(role='system',content=MATCH_PROMPT),dict(role='user',content=json.dumps(
                   dict(question=q,independent_answer=answer['answer'],offered_answer=candidate),ensure_ascii=False))]
        comparison = cache.chat(request,object_schema({'same_fact':{'type':'boolean'}}), 'blind_answer_match',64)
        comparable = json.loads(comparison['message']['content'])['same_fact']
        if type(comparable) is not bool:
            raise ValueError('Invalid answer-agreement decision')
        row['match_key'] = cache.log[-1]['key']
    row['semantic'] = comparable
    row['gate_semantic'] = accepted and comparable
    return row


def digest_text(value):
    from hashlib import sha256

    return sha256(value.encode('utf-8')).hexdigest()


def summary(rows, arm):
    supported = [r for r in rows if r['supported_label']]
    traps = [r for r in rows if not r['supported_label']]
    yes = sum(r[arm] for r in supported)
    no = sum(not r[arm] for r in traps)
    return dict(positives=len(supported),negatives=len(traps),accepted_supported=yes,rejected_traps=no,
                balanced_accuracy=(yes/len(supported)+no/len(traps))/2)


def experiment(out):
    reference = read_json(PUBLIC/'protocol.json')
    fresh = read_json(FRESH)
    if fresh['public_protocol_sha256']!=digest(PUBLIC/'protocol.json') or digest(SOURCE)!=reference['source_sha256']:
        raise ValueError('The public benchmark or previously used question list changed')
    qa = read_json(SOURCE)[reference['sample_index']]['qa']
    dev = read_json(PILOT/'protocol.json')
    selected = choose_holdout(qa,reference['questions'],fresh['questions'])
    plan = dict(seed=HOLDOUT_SEED,code_sha256=digest(Path(__file__)),dataset_sha256=digest(SOURCE),
                public_protocol_sha256=digest(PUBLIC/'protocol.json'),previous_question_list_sha256=digest(FRESH),
                development_protocol_sha256=digest(PILOT/'protocol.json'),
                development=dev['indices'],test=selected,budget=2000,arms=list(ARMS),
                selection='Select one blind-answer variant on development. Prefer balanced accuracy '
                          'while accepting at least all but one of the true candidates accepted by the direct baseline.',
                confirmation='Higher balanced accuracy and more correct rejections with at most one lost '
                             'supported candidate compared with direct choice on the fresh test.',
                scope='Single-hop correct candidates and benchmark traps. The independent answer sees only question and evidence.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The blind-choice protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    cache = ModelCache(max_calls=200,context_length=16384)
    if cache.digests!=reference['models'] or cache.digests!=read_json(PILOT/'summary.json')['models']:
        raise ValueError('Expected the same local models across both datasets')
    previous = []
    for i in dev['indices']:
        observation = read_json(PILOT/f'q{i:04}.json')
        context = dict(context=observation['context'],source_ids=compact_ids(observation['context']))
        previous.append(evaluate_case(cache,observation,context))
    development = {arm:summary(previous,arm) for arm in ARMS}
    baseline = development['direct']
    allowed = [a for a in ARMS if a!='direct'
               and development[a]['accepted_supported']>=baseline['accepted_supported']-1]
    selected_arm = max(allowed,key=lambda a:development[a]['balanced_accuracy']) if allowed else 'direct'
    selection = dict(arm=selected_arm,summary=development,protocol_sha256=digest(protocol))
    frozen = out/'development.json'
    if frozen.exists() and read_json(frozen)!=selection:
        raise ValueError('Development selection changed')
    if not frozen.exists():
        write_json(frozen,selection)
    print('Development selection:',selected_arm,development[selected_arm],flush=True)

    memory = candidate_contexts(PUBLIC,qa,selected,cache)
    rng = Random(HOLDOUT_SEED)
    test_rows = []
    for index in selected:
        q = qa[index]
        supported = q['category']==4
        candidate = str(q['answer'] if supported else q['adversarial_answer'])
        options = [candidate,REFUSAL]
        rng.shuffle(options)
        trial = dict(index=index,question=q['question'],candidate=candidate,option_order=options,supported_label=supported)
        test_rows.append(evaluate_case(cache,trial,memory[index]))
    results = {arm:summary(test_rows,arm) for arm in ARMS}
    old,new = results['direct'],results[selected_arm]
    passes = (new['balanced_accuracy']>old['balanced_accuracy']
              and new['rejected_traps']>old['rejected_traps']
              and new['accepted_supported']>=old['accepted_supported']-1)
    write_json(out/'scores.json',dict(protocol=plan,development=selection,test_summary=results,
                                     chosen_arm=selected_arm,passes_confirmation=passes,test_cases=test_rows,
                                     development_cases=previous,calls=cache.log,cloud_calls=0))
    print('Test:',results,'selected passes:',passes,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    experiment(parser.parse_args().output)

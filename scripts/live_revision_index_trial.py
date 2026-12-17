"""Test write-time search keys for confirmed revisions on fresh conversations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import DcuModel, file_hash
from scripts.live_version_priority_trial import BATCH, BUDGET, LIMIT, EXCLUDED, PROMPT, questions, register
from scripts.memconflict_pool_audit import contains, tokens
from scripts.memconflict_snapshots_trial import object_reply
from scripts.natural_update_trial import word_metrics


EXCLUDED_TESTS = {3, 4, 5, 6, 18, 20, 21, 22, 27, 28, 29}
SEED = 20261208596
PROFILES = 6
ARMS = ('plain', 'single_key', 'linked_text', 'linked_key')
SINGLE = (
    'Make one brief search entry for the most salient durable fact in this user statement. '
    'Name the subject and the specific attribute in concise words. Include one exact short quote from '
    'the statement that supports the entry. Do not assume that a fact changed. Output JSON only: '
    '{"key":"subject and attribute","quote":"exact quoted value"}. Use empty strings if none.'
)
LINKED = (
    'These are two related user statements in order, with one confirmed update. Write one brief search '
    'entry naming the shared subject and the specific attribute whose value changed. Ignore unrelated '
    'facts. Copy the old value exactly from the earlier statement and the new value exactly from '
    'the later statement. Output JSON only: {"key":"subject and attribute","old":"exact old value",'
    '"new":"exact new value"}. Use empty strings if the change is unclear.'
)


def freeze(data, out):
    base, histories = register(data, out/'sample', seed=SEED, excluded=EXCLUDED|EXCLUDED_TESTS,
                               profiles=PROFILES, require_kept=False)
    protocol = dict(base=base, code_sha256=file_hash(Path(__file__)), arms=list(ARMS),
                    single_writer=SINGLE, linked_writer=LINKED,
                    scope='Fresh personas. Evidence linking and answer prompts match all arms. Single keys summarize '
                          'each witness alone. Linked text indexes the earlier and later statements together. '
                          'Linked keys summarize the changed attribute with two quoted values. The cards are produced '
                          'before the answer questions are supplied. Each key is visible only after its own turn '
                          'and may improve the ranking of that version group. Answers see only original statements.')
    path=out/'protocol.json'
    if path.is_file() and read_json(path)!=protocol:
        raise ValueError('Version index protocol differs from registration')
    write_json(path,protocol)
    return protocol,histories


def source_notes(histories, case):
    latest = case['witnesses'][-1]
    result = []
    for row in histories[case['persona']]:
        result.append(row)
        if row['id']==latest:
            break
    return result


def keys_for_sample(cases, histories, model):
    witnesses = [{r['id']:r['text'] for r in source_notes(histories,c) if r['id'] in c['witnesses']} for c in cases]
    single_inputs = [(i,sid,witnesses[i][sid]) for i,c in enumerate(cases) for sid in c['witnesses']]
    linked_inputs = [(i,older,later) for i,c in enumerate(cases) for older,later in zip(c['witnesses'],c['witnesses'][1:])]
    plain_answers = model.generate_many(SINGLE,[text for _,_,text in single_inputs],160,BATCH)
    linked_answers = model.generate_many(LINKED,[json.dumps(dict(earlier=witnesses[i][old],later=witnesses[i][new]),
                            ensure_ascii=False) for i,old,new in linked_inputs],180,BATCH)
    cards = [{arm:{} for arm in ARMS} for _ in cases]
    trace = []
    for (i,sid,text), answer in zip(single_inputs,plain_answers,strict=True):
        entry = object_reply(answer)
        key, quote = entry.get('key'),entry.get('quote')
        valid = bool(isinstance(key,str) and isinstance(quote,str) and key.strip() and quote.strip()
                     and len(key)<=160 and len(quote)<=120 and quote in text)
        if valid:
            cards[i]['single_key'][sid] = key+' | '+quote
        trace.append(dict(episode=i,source=sid,arm='single_key',reply=answer,valid=valid))
    for (i,old,new), answer in zip(linked_inputs,linked_answers,strict=True):
        earlier,later = witnesses[i][old],witnesses[i][new]
        cards[i]['linked_text'][new] = f'Earlier statement: {earlier}\nLater statement: {later}'
        entry = object_reply(answer)
        key,before,after = (entry.get(k) for k in ('key','old','new'))
        valid = bool(all(isinstance(s,str) and s.strip() for s in (key,before,after)) and len(key)<=160
                     and max(len(before),len(after))<=120 and tokens(before)!=tokens(after)
                     and before in earlier and after in later)
        if valid:
            cards[i]['linked_key'][new] = f'{key} | earlier: {before} | later: {after}'
        trace.append(dict(episode=i,source=new,earlier=old,arm='linked_key',reply=answer,valid=valid))
    return cards,trace


def retrieve(protocol, histories, cards, encoder):
    results = []
    for case, key_map in zip(protocol['base']['cases'],cards,strict=True):
        notes = source_notes(histories,case)
        first, middle, latest = case['witnesses']
        replacements = {middle:first,latest:middle}
        order = {r['id']:i for i,r in enumerate(notes,1)}
        rows = [dict(persona=case['persona'],field=case['field'],witnesses=case['witnesses'],arms={},**q)
                for q in questions(case,order[first],order[middle])]
        for arm in ARMS:
            with LiveMemory(':memory:') as memory:
                for note in notes:
                    sid=note['id']
                    memory.append('trial',sid,note['text'],replaces=replacements.get(sid),search_key=key_map[arm].get(sid,''))
                for row in rows:
                    result=memory.recall('trial',row['text'],as_of=row.get('as_of'),limit=LIMIT,budget_bytes=BUDGET,
                                         view='versions' if arm=='plain' else 'indexed_versions',encoder=encoder,
                                         follow_possible=False)
                    row['arms'][arm]=dict(text=result['context'],sources=result['source_ids'],as_of=result['as_of'])
        print('Retrieved',case['persona'],case['field'],flush=True)
        results.extend(rows)
    return results


def target(row):
    return row['witnesses'][dict(current=2,previous=1,as_of=1,original=0,unchanged=0)[row['kind']]]


def summarize(rows):
    groups = dict(all=rows, **{k:[r for r in rows if r['kind']==k] for k in sorted({r['kind'] for r in rows})})
    return {k:dict(n=len(group),**{a:dict(cited_target=sum(target(r) in r['arms'][a]['sources'] for r in group),
                         correct=sum(r['arms'][a]['correct'] for r in group),
                         wrong_version=sum(r['arms'][a]['wrong_version'] for r in group),
                         f1=100*mean(r['arms'][a]['f1'] for r in group)) for a in ARMS}) for k,group in groups.items()}


def run(protocol, histories, args):
    model=DcuModel(args.model_dir,args.output/'receipts')
    encoder=get_encoder(args.encoder)
    cards,trace=keys_for_sample(protocol['base']['cases'],histories,model)
    write_json(args.output/'write_receipts.json',dict(protocol=protocol,cards=cards,candidates=trace))
    rows=retrieve(protocol,histories,cards,encoder)
    write_json(args.output/'retrieval.json',dict(protocol=protocol,cases=rows))
    prompts=[r['arms'][a]['text']+f"\nTurn boundary: {r['arms'][a]['as_of']}.\nQuestion: {r['text']}"
             for r in rows for a in ARMS]
    generated=iter(model.generate_many(PROMPT,prompts,40,BATCH))
    for row in rows:
        for arm in ARMS:
            answer=next(generated)
            actual=tokens(answer)
            expected=contains(actual,row['expected'])
            wrong=any(contains(actual,old) for old in row['alternatives'])
            view=row['arms'][arm]
            context=view.pop('text')
            view.update(answer=answer,correct=expected and not wrong,wrong_version=wrong and not expected,
                        f1=word_metrics(answer,row['expected'])[0],context_hash=sha256(context.encode()).hexdigest())
    summary=summarize(rows)
    write_json(args.output/'results.json',dict(protocol=protocol,summary=summary,cases=rows,
                    valid_keys={a:sum(t['valid'] for t in trace if t['arm']==a) for a in ('single_key','linked_key')},
                    attempted_keys={a:sum(t['arm']==a for t in trace) for a in ('single_key','linked_key')},
                    generated=model.fresh,batches=model.fresh_batches))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('register','run'))
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--encoder',type=Path)
    p.add_argument('--model-dir',type=Path)
    args=p.parse_args()
    protocol,histories=freeze(args.data,args.output)
    if args.phase=='run':
        if not args.encoder or not args.model_dir:
            p.error('run requires --encoder and --model-dir')
        run(protocol,histories,args)

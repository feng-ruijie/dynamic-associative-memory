"""Separate the evidence for earlier and later states on held-out MemConflict conversations."""
import argparse
import json
from pathlib import Path
from statistics import mean

from associative_memory.budget import count_tokens
from associative_memory.cli import read_json, write_json
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import DcuModel, file_hash
from scripts.memconflict_revision_trial import (BATCH, COUNTS, READER, build_cases, choose_pool, context, rankings)
from scripts.natural_update_trial import word_metrics


SEED = 20261208383
EXCLUDED = (8, 15, 25)
ARMS = ('dated', 'split_raw', 'snapshots')
SCOPE = (
    'Read the memory question. Return mode "transition" only if the user asks how a specific attribute '
    'changed or whether it stayed the same between an earlier time and a later time. A question seeking a '
    'single fact, a preference under a condition, or an answer to a contradiction without asking about '
    'an update is "lookup". For a transition give at most four short fields describing the attributes '
    'the question asks about, including the person if relevant. Output JSON: {"mode":"transition",'
    '"fields":["the user\'s employer"]} or {"mode":"lookup","fields":[]}.'
)
EXTRACT = (
    'Identify the latest directly supported user-stated value of each requested field in these statements. '
    'Use only the supplied period. Copy a short value verbatim from the cited statement. Do not mix '
    'different people, fields, events or conditions. Do not infer a state from a plan, suggestion or '
    'unsupported assumption. Omit any field with no unambiguous evidence. Return JSON: '
    '{"values":[{"field":"the exact requested field name","source":"id","value":"verbatim value"}]}. '
    'Keep the requested field names exactly as provided.'
)
STATE_TOKENS = 220


def object_reply(raw):
    try:
        value = json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def transition_fields(raw):
    parsed = object_reply(raw)
    fields = parsed.get('fields')
    if parsed.get('mode') != 'transition' or not isinstance(fields, list):
        return []
    return list(dict.fromkeys(f for f in fields[:4] if isinstance(f,str) and 0 < len(f.strip()) <= 100))


def snapshot(raw, fields, texts):
    candidates = object_reply(raw).get('values', [])
    if not isinstance(candidates,list):
        return {}
    grounded = {}
    ambiguous = set()
    for item in candidates:
        if not isinstance(item,dict):
            continue
        field, source, value = (item.get(k) for k in ('field','source','value'))
        if (not all(isinstance(x,str) for x in (field,source,value)) or field not in fields or source not in texts
                or not 0 < len(value.strip()) <= 100 or value not in texts[source]):
            continue
        old = grounded.get(field)
        if old and old['value'].casefold() != value.casefold():
            ambiguous.add(field)
        else:
            grounded[field] = dict(source=source, value=value)
    return {k:v for k,v in grounded.items() if k not in ambiguous}


def register(data, out):
    plan, histories = build_cases(data, out/'sample', seed=SEED, exclude_profiles=EXCLUDED)
    protocol = dict(sample=plan, code_sha256=file_hash(Path(__file__)), arms=list(ARMS),
                    classifier=SCOPE, estimator=EXTRACT, reader=READER, state_tokens=STATE_TOKENS,
                    scope='Timestamped evidence and extracted snapshots share the same raw pool. '
                          'Only questions independently classified as transitions '
                          'get split evidence. A time field is shown only when both periods provide values copied '
                          'from their own cited raw sources. The split_raw and snapshots arms use identical raw turns.')
    path = out/'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('Snapshot holdout protocol differs')
    write_json(path, protocol)
    return protocol, histories


def retrieve(protocol, histories, out, encoder):
    rows = []
    fingerprint = protocol['sample']['tokenizer_sha256']
    for case in protocol['sample']['cases']:
        notes = histories[case['persona']][:case['cutoff']]
        q = case['question']
        pool, lex = choose_pool(notes, q, case['session'])
        order, _ = rankings(encoder, q, notes, pool, lex, case['session'])
        earlier = [n for n in order if notes[n]['session'] < case['session']][:4]
        later = [n for n in order if notes[n]['session'] == case['session']][:4]
        interleaved = [i for k in range(max(len(earlier),len(later))) for group in (later,earlier) for i in group[k:k+1]]
        raw = context(notes, order, fingerprint)
        split = context(notes, interleaved, fingerprint)
        available = set(split['sources'])
        phases = [{notes[i]['id']: notes[i]['text'] for i in group if notes[i]['id'] in available}
                  for group in (earlier,later)]
        rows.append(dict(case=case, dated=raw, split=split, phases=phases))
        print(case['persona'],case['session'],case['qid'],'retrieved',flush=True)
    write_json(out/'retrieval.json',dict(protocol=protocol,cases=rows))


def score(protocol, out, model_dir):
    source = read_json(out/'retrieval.json')
    if source['protocol'] != protocol:
        raise ValueError('Snapshot retrieval differs from registration')
    rows = source['cases']
    model = DcuModel(model_dir,out/'receipts')
    classifications = model.generate_many(SCOPE, [r['case']['question'] for r in rows], 92, BATCH)
    targets = [transition_fields(raw) for raw in classifications]
    candidates = [(i, phase, sources) for i, r in enumerate(rows) if targets[i] and all(r['phases'])
                  for phase, sources in enumerate(r['phases'])]
    prompts = [json.dumps(dict(question=rows[i]['case']['question'], fields=targets[i], statements=sources),
                          ensure_ascii=False) for i, _, sources in candidates]
    answers = model.generate_many(EXTRACT, prompts, 240, BATCH)
    extracted = {(i,phase): snapshot(raw,targets[i],sources)
                 for (i,phase,sources),raw in zip(candidates,answers,strict=True)}
    fingerprint = protocol['sample']['tokenizer_sha256']
    evaluated = []
    for i, row in enumerate(rows):
        fields = targets[i]
        raw = row['dated']
        split = row['split'] if fields and all(row['phases']) else raw
        before, after = extracted.get((i,0),{}), extracted.get((i,1),{})
        lines = [f"{field}: earlier [{before[field]['source']}] {before[field]['value']!r}; "
                 f"later [{after[field]['source']}] {after[field]['value']!r}."
                 for field in fields if field in before and field in after]
        addition = '\n'.join(lines)
        if addition and count_tokens(addition, fingerprint) > STATE_TOKENS:
            addition = ''
        grounded = dict(text=split['text']+'\nPaired source values:\n'+addition, sources=split['sources']) if addition else split
        evaluated.append(dict(**row['case'], fields=fields, classification=classifications[i],
                              before=before, after=after, pair_notes=addition,
                              arms=dict(dated=dict(raw),split_raw=dict(split),snapshots=dict(grounded))))
    prompts = [r['arms'][a]['text']+f"\nQuestion as of {r['date']}: {r['question']}"
               for r in evaluated for a in ARMS]
    generated = iter(model.generate_many(READER, prompts, 86, BATCH))
    for row in evaluated:
        for a in ARMS:
            response = next(generated)
            gain, exact = word_metrics(response,row['reference'])
            row['arms'][a].update(answer=response, f1=gain, exact=exact)
    subgroups = dict(all=evaluated, grounded=[r for r in evaluated if r['pair_notes']])
    subgroups.update({kind:[r for r in evaluated if r['kind']==kind] for kind in COUNTS})
    summary = {kind:dict(n=len(items), routed=sum(bool(r['fields']) for r in items),
                         paired=sum(bool(r['pair_notes']) for r in items),
                         f1={a:100*mean(r['arms'][a]['f1'] for r in items) for a in ARMS})
               for kind,items in subgroups.items() if items}
    write_json(out/'results.json',dict(protocol=protocol,summary=summary,cases=evaluated,
                                     generated=model.fresh,batches=model.fresh_batches))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('register','retrieve','answer'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--encoder',type=Path)
    parser.add_argument('--model-dir',type=Path)
    args=parser.parse_args()
    protocol,histories=register(args.data,args.output)
    if args.phase == 'retrieve':
        retrieve(protocol,histories,args.output,get_encoder(args.encoder))
    elif args.phase == 'answer':
        score(protocol,args.output,args.model_dir)

"""Test grouped, ordered memory versions on published multi-update histories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.memconflict_pool_audit import contains, leaves, tokens, user_notes
from scripts.memconflict_revision_trial import DATASET, DATA_SHA, REVISION
from scripts.natural_update_trial import word_metrics


SEED = 20261208484
EXCLUDED = {0, 1, 2, 8, 9, 10, 12, 13, 14, 15, 17, 24, 25}
PROFILES = 6
ARMS = dict(raw='history', current_only='current', linked_versions='versions')
LIMIT = 6
BUDGET = 2700
BATCH = 8
PROMPT = (
    'Answer from the user statements. Higher turn numbers are later messages. If the question asks '
    'for the current value, use the applicable latest stated value at the supplied turn boundary. '
    'If it asks for a previous value, use the requested earlier period. A change to one detail leaves '
    'other supported details available. A linked chain shows related versions of a statement. Match '
    'the attribute in the question. Give only the requested value, or Unknown if it is not supported.'
)


def find_witness(rows, value, other_values):
    return next((row for row, text in rows if contains(text, value)
                 and all(not contains(text, other) for other in other_values)), None)


def episodes(persona, notes):
    by_session = defaultdict(list)
    for row in notes:
        by_session[row['session']].append((row, tokens(row['text'])))
    history = defaultdict(list)
    for session in sorted(persona['Full_Session_Chain'], key=lambda value: value['Session_ID']):
        for update in session.get('Updated_Attributes', []):
            before, after = leaves(update.get('Before')), leaves(update.get('After'))
            for path in sorted(before.keys() & after.keys()):
                old, new = before[path], after[path]
                if old != new and min(len(old), len(new)) >= 4:
                    history[(update['Attribute'], path)].append((session['Session_ID'], old, new, before, after))
    cases = []
    for (attribute, path), chain in history.items():
        for i, (earlier, later) in enumerate(zip(chain, chain[1:])):
            session1, old, middle, before1, after1 = earlier
            session2, last_old, latest, before2, after2 = later
            if middle != last_old or len({old, middle, latest}) != 3:
                continue
            lower = chain[i-1][0] if i else 0
            past = (item for s in sorted(by_session, reverse=True) if lower <= s < session1
                    for item in reversed(by_session[s]))
            earliest = find_witness(past, old, (middle, latest))
            first_change = find_witness(by_session[session1], middle, (old, latest))
            second_change = find_witness(by_session[session2], latest, (old, middle))
            if not all((earliest, first_change, second_change)):
                continue
            old_text = tokens(earliest['text'])
            fields = sorted(before1.keys() & after1.keys() & before2.keys() & after2.keys())
            independent = [(field, before1[field]) for field in fields if field != path and len(before1[field]) >= 4
                           and before1[field] == after1[field] == before2[field] == after2[field]
                           and contains(old_text, before1[field])]
            field = ' '.join(path).replace('_', ' ').lower() if path else attribute.replace('_', ' ').lower()
            kept = None
            if independent:
                key, value = independent[0]
                kept = dict(field=' '.join(key).replace('_', ' ').lower(), value=value)
            cases.append(dict(attribute=attribute, field=field, values=[old, middle, latest],
                              witnesses=[earliest['id'], first_change['id'], second_change['id']],
                              sessions=[earliest['session'], session1, session2], kept=kept))
    return cases


def register(data, out, *, seed=SEED, excluded=EXCLUDED, profiles=PROFILES, require_kept=True):
    if file_hash(data) != DATA_SHA:
        raise ValueError('MemConflict release differs from the fixed source')
    rng = Random(seed)
    available = []
    with data.open(encoding='utf-8') as inp:
        for i, line in enumerate(inp):
            if i in excluded or not line.strip():
                continue
            persona = json.loads(line)
            notes = list(user_notes(persona))
            candidates = episodes(persona, notes)
            if len(candidates) >= 2 and (not require_kept or any(c['kept'] for c in candidates)):
                available.append((i, notes, candidates))
    cases, histories = [], {}
    for pid, notes, candidates in rng.sample(available, profiles):
        stable = rng.choice([c for c in candidates if c['kept']] or candidates)
        other = rng.choice([c for c in candidates if c != stable])
        histories[pid] = notes
        for case in (stable, other):
            cases.append(dict(persona=pid, **case))
    protocol = dict(dataset=DATASET, revision=REVISION, data_sha256=DATA_SHA, seed=seed, require_kept=require_kept,
                    excluded=sorted(excluded), cases=cases, arms=ARMS, limit=LIMIT, byte_budget=BUDGET,
                    code_sha256=file_hash(Path(__file__)), memory_sha256=file_hash(Path('associative_memory/live_memory.py')),
                    model_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES), embedding_sha256=EMBED_SHA,
                    prompt=PROMPT, precision='BF16', batch_size=BATCH,
                    scope='Published user turns with two consecutive changes whose three values appear explicitly '
                          'in separate original messages. Published update metadata simulates confirmation of the '
                          'two links; it is used for selection and scoring. All arms store identical original turns '
                          'in message order and answer from the same byte and record budget. For episodes with an '
                          'unchanged attribute in an earlier linked message, include a question about it. Questions are '
                          'generated from the attribute names. This measures use of confirmed links, separately '
                          'from automatic recognition of corrections.')
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.is_file() and read_json(path) != protocol:
        raise ValueError('Registered version protocol changed')
    write_json(path, protocol)
    print('Frozen episodes:',len(cases),'personas:',sorted(histories),flush=True)
    return protocol,histories


def questions(case, first, second):
    field = case['field']
    old,middle,new = case['values']
    rows = [dict(kind='current', text=f"What is the user's current {field}?", expected=new, alternatives=[old,middle]),
            dict(kind='previous', text=f"What was the user's {field} just before the most recent change?",
                 expected=middle, alternatives=[old,new]),
            dict(kind='as_of', text=f"What is the user's {field} at the supplied turn boundary?",
                 expected=middle, alternatives=[old,new], as_of=second),
            dict(kind='original', text=f"What was the user's {field} at the supplied turn boundary?",
                 expected=old, alternatives=[middle,new], as_of=first)]
    if case['kept']:
        kept=case['kept']
        rows.append(dict(kind='unchanged',text=f"What is the user's {kept['field']}?",expected=kept['value'],alternatives=[]))
    return rows


def prepare(protocol, histories, out, encoder=None):
    prepared = []
    for case in protocol['cases']:
        old, middle, latest = case['witnesses']
        order = {}
        replaces = {middle:old,latest:middle}
        with LiveMemory(':memory:') as memory:
            for turn in histories[case['persona']]:
                identity = turn['id']
                order[identity] = memory.append('trial', identity, turn['text'], replaces=replaces.get(identity))
                if identity == latest:
                    break
            for q in questions(case,order[old],order[middle]):
                arms = {}
                for arm, view in ARMS.items():
                    raw = memory.recall('trial',q['text'],view=view,as_of=q.get('as_of'),limit=LIMIT,budget_bytes=BUDGET,
                                        encoder=encoder,follow_possible=False)
                    arms[arm] = dict(text=raw['context'], sources=raw['source_ids'], as_of=raw['as_of'])
                prepared.append(dict(persona=case['persona'],field=case['field'],witnesses=case['witnesses'],
                                     update_turns=[order[key] for key in case['witnesses']],**q,arms=arms))
        print('Prepared',case['persona'],case['field'],case['sessions'],flush=True)
    write_json(out/'retrieval.json',dict(protocol=protocol,cases=prepared))


def summarize(rows):
    subsets = dict(all=rows)
    subsets.update({k:[r for r in rows if r['kind']==k] for k in sorted({r['kind'] for r in rows})})
    return {k:dict(n=len(group),**{arm:dict(correct=sum(r['arms'][arm]['correct'] for r in group),
                                         wrong_version=sum(r['arms'][arm]['wrong_version'] for r in group),
                                         f1=100*mean(r['arms'][arm]['f1'] for r in group)) for arm in ARMS})
            for k,group in subsets.items()}


def score(protocol,out,model_dir):
    retrieved = read_json(out/'retrieval.json')
    if retrieved['protocol'] != protocol:
        raise ValueError('Version retrieval differs from the registered trial')
    rows = retrieved['cases']
    model = DcuModel(model_dir,out/'receipts')
    prompts = [r['arms'][a]['text']+f"\nTurn boundary: {r['arms'][a]['as_of']}.\nQuestion: {r['text']}"
               for r in rows for a in ARMS]
    generated = iter(model.generate_many(PROMPT,prompts,40,BATCH))
    for row in rows:
        for arm in ARMS:
            answer = next(generated)
            observed = tokens(answer)
            expected = contains(observed,row['expected'])
            stale = any(contains(observed,v) for v in row['alternatives'])
            f1, _ = word_metrics(answer,row['expected'])
            row['arms'][arm].update(answer=answer,correct=expected and not stale,wrong_version=stale and not expected,f1=f1)
    summary = summarize(rows)
    write_json(out/'results.json',dict(protocol=protocol,cases=rows,summary=summary,generated=model.fresh,batches=model.fresh_batches))
    print(summary,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('register','retrieve','answer'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--encoder',type=Path)
    parser.add_argument('--model-dir',type=Path)
    args=parser.parse_args()
    protocol,histories=register(args.data,args.output)
    if args.phase=='retrieve':
        prepare(protocol,histories,args.output,get_encoder(args.encoder) if args.encoder else None)
    elif args.phase=='answer':
        score(protocol,args.output,args.model_dir)

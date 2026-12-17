"""Separate recent evidence selection from state extraction on fresh MemConflict personas."""
import argparse
import json
from pathlib import Path
from statistics import mean

from associative_memory.budget import count_tokens
from associative_memory.cli import read_json, write_json
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import DcuModel, file_hash
from scripts.memconflict_revision_trial import BATCH, COUNTS, READER, build_cases, choose_pool, context, rankings
from scripts.memconflict_snapshots_trial import EXTRACT, SCOPE, STATE_TOKENS, snapshot, transition_fields
from scripts.natural_update_trial import word_metrics


SEED = 20261208453
EXCLUDED = (1, 8, 10, 13, 15, 25)
PROFILE_COUNT = 6
PAST_POOL = 12
PER_PERIOD = 4
ARMS = ('dated', 'semantic_split', 'semantic_snapshots', 'recent_split', 'recent_snapshots')
PHASE_METHODS = ('semantic', 'recent')


def recent_candidates(order, notes):
    """Keep the best semantic match and diversify by the latest relevant sessions."""
    if not order:
        return []
    strongest = order[0]
    by_session = {notes[strongest]['session']: strongest}
    for number in order[:PAST_POOL]:
        by_session.setdefault(notes[number]['session'], number)
    recent = [by_session[s] for s in sorted(by_session, reverse=True) if by_session[s] != strongest]
    return list(dict.fromkeys([strongest, *recent, *order[:PAST_POOL]]))[:PER_PERIOD]


def paired_context(notes, earlier, later, fingerprint):
    # Alternate the two periods before packing, then render them in chronological order.
    interleaved = [i for k in range(max(len(earlier), len(later))) for group in (later, earlier) for i in group[k:k+1]]
    raw = context(notes, interleaved, fingerprint)
    selected = set(raw['sources'])
    phases = [[dict(id=notes[i]['id'], date=notes[i]['date'], text=notes[i]['text'])
               for i in sorted(group) if notes[i]['id'] in selected] for group in (earlier, later)]
    return dict(raw=raw, phases=phases)


def register(data, out):
    plan, histories = build_cases(data, out/'sample', seed=SEED, exclude_profiles=EXCLUDED,
                                  profile_count=PROFILE_COUNT)
    protocol = dict(sample=plan, code_sha256=file_hash(Path(__file__)), arms=list(ARMS), classifier=SCOPE,
                    extractor=EXTRACT, reader=READER, earlier_pool=PAST_POOL, per_period=PER_PERIOD,
                    state_note_cap_tokens=STATE_TOKENS, scope='New MemConflict personas disjoint from both '
                    'earlier trials. The semantic split uses the four highest-ranked earlier notes. '
                    'The recent split keeps the strongest semantic hit and prefers separate recent sessions '
                    'within the first twelve earlier candidates. Both use the same four current candidates. '
                    'Every snapshot arm uses exactly the same raw turns as its corresponding split arm. '
                    'Evidence-only and snapshot runs both use dated raw notes; verified state notes use '
                    'quotes copied from their own period. Only independent transition classification enables splitting.')
    path = out/'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('The registered recency experiment changed')
    write_json(path, protocol)
    return protocol, histories


def retrieve(protocol, histories, out, encoder):
    records = []
    fingerprint = protocol['sample']['tokenizer_sha256']
    for case in protocol['sample']['cases']:
        notes = histories[case['persona']][:case['cutoff']]
        pool, lex = choose_pool(notes, case['question'], case['session'])
        order, _ = rankings(encoder, case['question'], notes, pool, lex, case['session'])
        older = [i for i in order if notes[i]['session'] < case['session']]
        current = [i for i in order if notes[i]['session'] == case['session']][:PER_PERIOD]
        views = dict(semantic=paired_context(notes, older[:PER_PERIOD], current, fingerprint),
                     recent=paired_context(notes, recent_candidates(older, notes), current, fingerprint))
        records.append(dict(case=case, dated=context(notes, order, fingerprint), views=views))
        print(case['persona'], case['session'], case['qid'], 'retrieved', flush=True)
    write_json(out/'retrieval.json',dict(protocol=protocol,cases=records))


def score(protocol, out, model_dir):
    retrieval = read_json(out/'retrieval.json')
    if retrieval['protocol'] != protocol:
        raise ValueError('Prepared retrieval differs from the registered protocol')
    rows = retrieval['cases']
    model = DcuModel(model_dir,out/'receipts')
    classifiers = model.generate_many(SCOPE,[r['case']['question'] for r in rows],92,BATCH)
    fields = [transition_fields(raw) for raw in classifiers]
    requests = [(i, method, period, sources) for i,r in enumerate(rows) if fields[i]
                for method in PHASE_METHODS if all(r['views'][method]['phases'])
                for period,sources in enumerate(r['views'][method]['phases'])]
    prompts = [json.dumps(dict(question=rows[i]['case']['question'], fields=fields[i], statements=sources),
                          ensure_ascii=False) for i,_,_,sources in requests]
    extracted = model.generate_many(EXTRACT,prompts,240,BATCH)
    states = {(i,method,period): snapshot(raw,fields[i],{r['id']:r['text'] for r in sources})
              for (i,method,period,sources),raw in zip(requests,extracted,strict=True)}
    fingerprint = protocol['sample']['tokenizer_sha256']
    evaluated = []
    for i,row in enumerate(rows):
        arms = dict(dated=dict(row['dated']))
        layouts = {}
        for method in PHASE_METHODS:
            view = row['views'][method]
            raw = view['raw'] if fields[i] and all(view['phases']) else row['dated']
            before = states.get((i,method,0),{})
            after = states.get((i,method,1),{})
            # Put the date on every value so the answerer can check the source chronology.
            dates = {r['id']:r['date'] for group in view['phases'] for r in group}
            lines = [f"{field}: earlier ({dates[before[field]['source']]}, [{before[field]['source']}]) "
                     f"{before[field]['value']!r}; later ({dates[after[field]['source']]}, [{after[field]['source']}]) "
                     f"{after[field]['value']!r}." for field in fields[i] if field in before and field in after]
            note = '\n'.join(lines)
            if note and count_tokens(note,fingerprint) > STATE_TOKENS:
                note = ''
            layouts[method] = dict(before=before,after=after,note=note)
            arms[method+'_split'] = dict(raw)
            arms[method+'_snapshots'] = dict(text=raw['text']+'\nPaired source values:\n'+note,
                                              sources=raw['sources']) if note else dict(raw)
        evaluated.append(dict(**row['case'], fields=fields[i], classification=classifiers[i], layouts=layouts, arms=arms))
    prompts = [r['arms'][a]['text']+f"\nQuestion as of {r['date']}: {r['question']}" for r in evaluated for a in ARMS]
    answers = iter(model.generate_many(READER,prompts,86,BATCH))
    for row in evaluated:
        for arm in ARMS:
            answer = next(answers)
            f1, exact = word_metrics(answer,row['reference'])
            row['arms'][arm].update(answer=answer,f1=f1,exact=exact)
    groups = {'all': evaluated, **{k:[r for r in evaluated if r['kind']==k] for k in COUNTS}}
    summary = {key:dict(n=len(items), routed=sum(bool(r['fields']) for r in items),
                        paired={method:sum(bool(r['layouts'][method]['note']) for r in items) for method in PHASE_METHODS},
                        f1={arm:100*mean(r['arms'][arm]['f1'] for r in items) for arm in ARMS})
               for key,items in groups.items()}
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
    args = parser.parse_args()
    protocol,histories=register(args.data,args.output)
    if args.phase == 'retrieve':
        retrieve(protocol,histories,args.output,get_encoder(args.encoder))
    elif args.phase == 'answer':
        score(protocol,args.output,args.model_dir)

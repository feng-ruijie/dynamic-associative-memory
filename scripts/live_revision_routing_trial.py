"""Test revision links against delayed, terse corrections in real dialogue histories."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory, render_turn
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import ANSWER_PROMPT, DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


CASES = (
    ('conv-26', 82, 'literacy programs'), ('conv-26', 85, 'visiting art museums'),
    ('conv-26', 118, 'the northern lights'), ('conv-26', 123, 'a rabbit'),
    ('conv-42', 116, 'reading detective novels'), ('conv-42', 135, 'serve it at a neighborhood picnic'),
    ('conv-42', 154, 'a school science show'), ('conv-42', 165, 'a shelf of board games'),
    ('conv-49', 100, 'his wallet'), ('conv-49', 111, 'stationary cycling'),
    ('conv-49', 118, 'a broken camera app'), ('conv-49', 138, 'evening walks'),
)
ARMS = ('history_index', 'latest_turns', 'mask_stale', 'follow_revision')
LIMIT = 6
BUDGET = 6000
DELAY = 24
REVISION = 'confirmed-revision'


def register(out):
    corpus = {s['sample_id']: s for s in read_json(SOURCE)}
    plan = dict(cases=list(map(list, CASES)), dialogues=sorted({r[0] for r in CASES}),
                code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path(__file__).parents[1]/'associative_memory/live_memory.py'),
                source_sha256=digest(SOURCE), reader_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES),
                embedding_model='Qwen3-Embedding-0.6B BF16', arms=list(ARMS),
                limit=LIMIT, byte_budget=BUDGET, delay_turns=DELAY,
                scope='Original questions and full recorded dialogue histories from LoCoMo. '
                'Corrections and their values are controlled insertions, not original LoCoMo events. '
                'A user confirms the correction target; all arms receive the same terse new text. '
                'Delayed queries occur after real messages from another dialogue are appended.')
    out.mkdir(parents=True, exist_ok=True)
    destination = out/'protocol.json'
    if destination.exists() and read_json(destination) != plan:
        raise ValueError('The registered routing experiment changed')
    if not destination.exists():
        write_json(destination, plan)
    print(len(CASES), 'original questions with controlled corrections', flush=True)
    return plan, corpus


def recent(memory, namespace):
    selected = []
    for turn in reversed(memory.turns(namespace)[-LIMIT:]):
        next_context = '\n'.join(render_turn(r) for r in [turn, *selected])
        if len(next_context.encode()) <= BUDGET:
            selected.insert(0, turn)
    return dict(context='\n'.join(render_turn(r) for r in selected), source_ids=[x['turn_id'] for x in selected])


def retrieve(plan, corpus, out, encoder):
    turns = {name: raw_history(corpus[name])['namespaces'][0]['raw_interactions'] for name in plan['dialogues']}
    encoder.encode_many(['\n'+t['content'] for group in turns.values() for t in group])
    groups = plan['dialogues']
    rows = []
    for name, index, replacement in plan['cases']:
        sample = corpus[name]
        q = sample['qa'][index]
        annotated = q['evidence']
        if len(annotated) != 1 or q['category'] != 4:
            raise ValueError('Expected a single annotated source turn for the correction')
        old = annotated[0]
        later = groups[(groups.index(name)+1)%len(groups)]
        other = turns[later]
        tail = other[11:11+DELAY]
        ns = f'{name}-{index:04}'
        with LiveMemory(':memory:') as memory:
            for turn in turns[name]:
                memory.append(ns, turn['interaction_id'], turn['content'])
            initial = memory.recall(ns, q['question'], limit=LIMIT, budget_bytes=BUDGET, encoder=encoder)
            memory.append(ns, REVISION, f'Correction to the previous record: use {replacement}.', replaces=old)
            evidence = {}
            for stage in ('immediate', 'delayed'):
                if stage == 'delayed':
                    for turn in tail:
                        memory.append(ns, f"other-{turn['interaction_id']}", turn['content'])
                evidence[stage] = {
                    'history_index': memory.recall(ns, q['question'], view='history', limit=LIMIT,
                                                   budget_bytes=BUDGET, encoder=encoder),
                    'latest_turns': recent(memory, ns),
                    'mask_stale': memory.recall(ns, q['question'], limit=LIMIT, budget_bytes=BUDGET,
                                                encoder=encoder, follow_revisions=False),
                    'follow_revision': memory.recall(ns, q['question'], limit=LIMIT, budget_bytes=BUDGET, encoder=encoder),
                }
                if any(old in evidence[stage][arm]['source_ids'] for arm in ('mask_stale', 'follow_revision')):
                    raise ValueError('A current-view result exposed the corrected old turn')
            as_of = memory.recall(ns, q['question'], as_of=initial['as_of'], limit=LIMIT, budget_bytes=BUDGET,
                                  encoder=encoder)
            if as_of['context_hash'] != initial['context_hash'] or REVISION in initial['source_ids']:
                raise ValueError('Later user turns changed an earlier query')
            rows.append(dict(namespace=name, index=index, old=old, original=initial['source_ids'], arms=evidence))
        print(name, index, 'delayed', {arm: REVISION in evidence['delayed'][arm]['source_ids'] for arm in ARMS}, flush=True)
    summary = {phase: {arm: dict(current_hits=sum(REVISION in r['arms'][phase][arm]['source_ids'] for r in rows),
                                 stale_hits=sum(r['old'] in r['arms'][phase][arm]['source_ids'] for r in rows))
                       for arm in ARMS} for phase in ('immediate','delayed')}
    write_json(out/'retrieval.json', dict(protocol=plan, cases=rows, summary=summary))
    print('Revision retrieval', summary, flush=True)


def read_delayed(plan, corpus, out, model):
    retrieval = read_json(out/'retrieval.json')
    if retrieval['protocol'] != plan:
        raise ValueError('Saved retrieval uses another revision protocol')
    qa_class, score = author_scorer()
    replacements = {(ns,i): target for ns,i,target in plan['cases']}
    cases = []
    for row in retrieval['cases']:
        ns, idx = row['namespace'], row['index']
        q = corpus[ns]['qa'][idx]
        target = replacements[ns,idx]
        label = qa_class(question=q['question'], answer=target, evidence=[REVISION], category=4)
        old = qa_class(question=q['question'], answer=str(q['answer']), evidence=q['evidence'], category=4)
        answers = {}
        for arm, evidence in row['arms']['delayed'].items():
            question = 'According to the latest confirmed record, ' + q['question'][0].lower() + q['question'][1:]
            answer = model.generate(ANSWER_PROMPT, evidence['context']+'\nQuestion: '+question, 48)
            answers[arm] = dict(answer=answer, current_f1=score(answer, label, False)[1]['f1'],
                                old_f1=score(answer, old, False)[1]['f1'],
                                has_revision=REVISION in evidence['source_ids'])
        cases.append(dict(namespace=ns, index=idx, answers=answers))
        print(ns, idx, 'delayed answers complete', flush=True)
    summary = {arm: dict(current_f1=100*mean(r['answers'][arm]['current_f1'] for r in cases),
                         old_f1=100*mean(r['answers'][arm]['old_f1'] for r in cases),
                         exact=sum(r['answers'][arm]['current_f1']==1 for r in cases)) for arm in ARMS}
    write_json(out/'answers.json', dict(protocol=plan, cases=cases, summary=summary, fresh_calls=model.fresh))
    print('Delayed answer summary', summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('register', 'retrieve', 'answer'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--encoder', type=Path)
    p.add_argument('--model-dir', type=Path)
    args = p.parse_args()
    registered, corpus = register(args.output)
    if args.action == 'retrieve':
        retrieve(registered, corpus, args.output, get_encoder(args.encoder))
    elif args.action == 'answer':
        read_delayed(registered, corpus, args.output, DcuModel(args.model_dir, args.output/'answer_receipts'))

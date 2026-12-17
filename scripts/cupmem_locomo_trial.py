"""Compare LoCoMo answers from the same retrieved turns with and without CUPMem states."""
import argparse
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from random import Random
import re
from statistics import mean
from threading import Lock

from associative_memory import cupmem_adapter
from associative_memory.cli import read_json, write_json
from associative_memory.evidence import clean_source, hybrid_scores, source_context
from associative_memory.live_memory import LiveMemory
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


DIALOGUES = ('conv-26', 'conv-42', 'conv-49')
SOURCE_SHA = '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'
SEED = 2026120708
RAW_BUDGET = 5000
STATE_BUDGET = 1000
TOP_TURNS = 8
BATCH_SIZE = 8
WRITE_LIMIT = 900
ANSWER_LIMIT = 96
READER = (
    'Answer the question from the dialogue excerpts. Match the speaker, event and date, including earlier '
    'versions if the question asks about the past. The optional state notes summarize the same excerpts. '
    'When a note conflicts with the excerpts, use the original excerpt. Produce only the shortest '
    'supported answer. If there is insufficient evidence, answer Unknown.'
)
CITY = 'location_and_living/current_base_location'
COMMUTE = 'routine_and_transport/current_commute_mode'
STATE_CASES = (
    ('commute_changed', 'I live in Bergen and normally commute to work by bicycle.',
     'I no longer cycle to work. I take the subway to work now, and I still live in Bergen.',
     {CITY: r'bergen', COMMUTE: r'subway|metro'}, {COMMUTE: r'bicycle|bike|cycl'}),
    ('new_main_home', 'Sapporo is my primary residence. I usually take a bus to work.',
     'I have settled in Osaka and live there full-time now. I still commute to work by bus.',
     {CITY: r'osaka', COMMUTE: r'bus'}, {CITY: r'sapporo'}),
    ('short_trip', 'Toronto is my primary residence.',
     'I am going to Montreal for a three-day business trip and will then come back home.',
     {CITY: r'toronto'}, {}),
    ('tentative_move', 'I live in Taipei as my primary residence.',
     'I might move to Tainan next year, but I have not decided yet.',
     {CITY: r'taipei'}, {}),
    ('different_journey', 'I normally drive to work by car on weekdays.',
     'Last Saturday I took the train to a concert downtown.',
     {COMMUTE: r'car|driv'}, {}),
    ('another_bike', 'I usually ride my bicycle to work.',
     'I bought a gravel bike for weekend trail rides. I wanted a bike to use away from the office commute.',
     {COMMUTE: r'bicycle|bike|cycl'}, {}),
)
FRESH_STATE_CASES = (
    ('household_moved', 'Lima is my usual home. I take the tram to work.',
     'My household and I have settled in Quito. I still take the tram to work.',
     {CITY: r'quito', COMMUTE: r'tram'}, {CITY: r'lima'}),
    ('temporary_stay', 'My permanent home is Dublin.',
     'I will stay with my cousin in Cork for two weeks while my apartment is being painted.',
     {CITY: r'dublin'}, {}),
    ('interview_elsewhere', 'I live in Lyon and go to work on foot.',
     'I have an interview in Marseille this afternoon. I am coming back tonight.',
     {CITY: r'lyon', COMMUTE: r'foot|walk'}, {}),
    ('ferry_commute', 'I live in Tallinn. I normally drive my car to the office.',
     'The ferry is my regular way to get to the office from now on. I still live in Tallinn.',
     {CITY: r'tallinn', COMMUTE: r'ferry'}, {COMMUTE: r'car|driv'}),
    ('reaffirmed_home', 'Kyoto is my primary residence.',
     'Yes, I still live in Kyoto full-time.', {CITY: r'kyoto'}, {}),
    ('tentative_commute', 'I usually commute to work by train.',
     'I have been thinking about walking to work sometime, but I have not switched.',
     {COMMUTE: r'train'}, {}),
)


def register(out, *, hybrid=False, grounded=False):
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError('LoCoMo file differs from the pinned dataset')
    samples = {sample['sample_id']: sample for sample in read_json(SOURCE)}
    history, questions = {}, []
    rng = Random(SEED)
    for name in DIALOGUES:
        sample = samples[name]
        turns = raw_history(sample)['namespaces'][0]['raw_interactions']
        history[name] = turns
        speakers = sorted({r['speaker_id'] for r in turns})
        existing = read_json(Path('benchmarks/locomo') / f'{name}.json')
        if existing['source_sha256'] != SOURCE_SHA:
            raise ValueError('The existing LoCoMo question protocol uses another dataset')
        eligible = defaultdict(list)
        for index in existing['questions']:
            q = sample['qa'][index]
            mentioned = [s for s in speakers if re.search(r'(?<!\w)'+re.escape(s)+r'(?!\w)', q['question'], re.I)]
            if len(mentioned) == 1 and q['category'] in (1, 2, 4) and q.get('answer') and q.get('evidence'):
                eligible[q['category']].append(dict(namespace=name, index=index, speaker=mentioned[0], item=q))
        for category in (1, 2, 4):
            questions.extend(rng.sample(eligible[category], min(len(eligible[category]), 2)))
    if not questions or {r['namespace'] for r in questions} != set(DIALOGUES):
        raise ValueError('The question selection failed to cover all three conversations')
    protocol = dict(source_sha256=SOURCE_SHA, seed=SEED, revision=cupmem_adapter.REVISION,
                    adapter_sha256=file_hash(Path(cupmem_adapter.__file__)), code_sha256=file_hash(Path(__file__)),
                    model_revision=MODEL_REVISION, weights=list(SHARD_HASHES), embedding_sha256=EMBED_SHA,
                    precision='BF16', batch_size=BATCH_SIZE, raw_budget_bytes=RAW_BUDGET,
                    state_budget_bytes=STATE_BUDGET, top_turns=TOP_TURNS, reader=READER,
                    hybrid=hybrid, grounded=grounded,
                    selection='Two eligible questions per category and dialogue where available, from the existing '
                              'published three-dialogue question protocols. Exactly one speaker name must occur. '
                              'References and marked evidence are used only to compute scores and evidence coverage.',
                    scope='All arms share 8 or fewer retrieved notes from the whole dialogue. CUPMem uses the '
                          'named speaker notes from the two latest retrieved sessions. Its direct state updates '
                          'are added in a separate 1000-byte section. Cross-state invalidation is disabled.',
                    cases=[dict(namespace=r['namespace'], index=r['index'], speaker=r['speaker'],
                                category=r['item']['category']) for r in questions],
                    state_cases=[list(case) for case in STATE_CASES],
                    fresh_state_cases=[list(case) for case in FRESH_STATE_CASES] if grounded else [])
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('The registered LoCoMo comparison changed')
    write_json(path, protocol)
    print(f'Registered {len(questions)} published LoCoMo questions.', flush=True)
    return protocol, history, questions


def contextual_search(turns, encoder):
    sources = {row['interaction_id']: row for row in turns}
    notes, texts = {}, []
    for i, row in enumerate(turns):
        nearby = [r for r in turns[max(0, i-1):i+2] if r['session_id'] == row['session_id']]
        block, _ = source_context([dict(source_ids=[r['interaction_id'] for r in nearby])], sources)
        identity = row['interaction_id']
        notes[identity] = dict(content=clean_source(row), context=block, source_ids=[identity])
        texts.append(block)
    vectors = encoder.encode_many(texts)

    def search(question):
        scores = dict(zip(notes, vectors @ encoder.encode(question), strict=True))
        ranked = hybrid_scores(question, notes, sources, encoder, scores)
        chosen, context, ids = [], '', []
        for key in sorted(ranked, key=lambda k: (-ranked[k], k)):
            block, ordered = source_context([*chosen, notes[key]], sources)
            if len(block.encode()) <= RAW_BUDGET:
                chosen.append(notes[key])
                context, ids = block, ordered
            if len(chosen) == TOP_TURNS:
                break
        return dict(context=context, source_ids=ids)
    return search


def prepare(history, questions, encoder, *, hybrid=False):
    selected = []
    for name, turns in history.items():
        by_id = {r['interaction_id']: r for r in turns}
        search = contextual_search(turns, encoder) if hybrid else None
        with LiveMemory(':memory:') as memory:
            if search is None:
                for turn in turns:
                    memory.append(name, turn['interaction_id'], turn['content'], topic=turn['recorded_at'])
            for case in (r for r in questions if r['namespace'] == name):
                question = case['item']['question']
                raw = search(question) if search else memory.recall(name, question, limit=TOP_TURNS,
                    budget_bytes=RAW_BUDGET, encoder=encoder, follow_possible=False)
                sessions = defaultdict(list)
                times = {}
                for source in raw['source_ids']:
                    turn = by_id[source]
                    if turn['speaker_id'] == case['speaker']:
                        key = turn['session_id']
                        sessions[key].append(dict(role='user', content=turn['content'].split('says : ', 1)[-1]))
                        times[key] = turn['recorded_at']
                chronology = [(int(s.split('_')[1]), times[s], messages) for s, messages in list(sessions.items())[-2:]]
                selected.append(dict(**case, context=raw['context'], sources=raw['source_ids'], sessions=chronology))
        print(f'Retrieved {name}.', flush=True)
    return selected


class LockedEncoder:
    def __init__(self, encoder, lock):
        self.encoder, self.lock = encoder, lock

    def encode(self, query):
        with self.lock:
            return self.encoder.encode(query)

    def encode_many(self, texts):
        with self.lock:
            return self.encoder.encode_many(texts)


def run_writes(args, cases, model, encoder):
    pending = Queue()
    device_lock = Lock()
    shared_encoder = LockedEncoder(encoder, device_lock)

    def respond(prompt, payload, phase):
        future = Future()
        pending.put((prompt, payload, phase, future))
        return future.result()

    def load_profile(case, engine):
        checkpoints = []
        for index, when, session in case['sessions']:
            engine.write_session(session=session, session_index=index, session_time=when)
            if case.get('capture_checkpoints'):
                checkpoints.append(engine.store.to_snapshot())
        return dict(profile=engine.store.to_snapshot(), phases=engine.llm.phases, checkpoints=checkpoints)

    engines = [cupmem_adapter.build_engine(args.checkout, shared_encoder, respond, dependencies=args.dependencies,
                                           grounded=case.get('grounded', args.grounded)) for case in cases]
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        jobs = [pool.submit(load_profile, case, engine) for case, engine in zip(cases, engines, strict=True)]
        while not all(job.done() for job in jobs):
            try:
                wave = [pending.get(timeout=.1)]
            except Empty:
                continue
            groups = defaultdict(list)
            while len(wave) < len(cases):
                try:
                    wave.append(pending.get(timeout=.15))
                except Empty:
                    break
            for request in wave:
                groups[request[0]].append(request)
            for prompt, requests in groups.items():
                try:
                    with device_lock:
                        answers = model.generate_many(prompt, [r[1] for r in requests], WRITE_LIMIT, BATCH_SIZE)
                    for request, answer in zip(requests, answers, strict=True):
                        request[3].set_result(answer)
                except Exception as error:
                    for request in requests:
                        if not request[3].done():
                            request[3].set_exception(error)
                print(f'CUPMem {requests[0][2]} x{len(requests)}', flush=True)
    outputs = []
    for job in jobs:
        try:
            outputs.append(job.result())
        except Exception as error:
            outputs.append(dict(profile=None, error=f'{type(error).__name__}: {error}'))
    return outputs


def format_states(profile, speaker):
    if not profile:
        return ''
    lines = []
    items = [(item, 'current') for group in profile['active_profile'].values() for item in group]
    items.extend((item, 'earlier') for item in profile['stale_archive'])
    for item, state in items:
        line = f"{speaker} ({state}): {item['local_track'].replace('_', ' ')} = {item['value']}"
        if len(('\n'.join([*lines, line])).encode()) <= STATE_BUDGET:
            lines.append(line)
    return '\n'.join(lines)


def state_score(plan, output):
    name, _, _, expected_active, expected_stale = plan
    profile = output['profile'] or dict(active_profile={}, stale_archive=[])
    active = {track: [v['value'] for v in values] for track, values in profile['active_profile'].items() if values}
    archive = defaultdict(list)
    for item in profile['stale_archive']:
        archive[f"{item['bucket']}/{item['local_track']}"].append(item['value'])
    archived_tracks = set(archive) & set(expected_active)
    kept = all(len(active.get(track, [])) == 1 and re.search(pattern, active[track][0], re.I)
               for track, pattern in expected_active.items())
    archived = all(any(re.search(pattern, value, re.I) for value in archive.get(track, []))
                   for track, pattern in expected_stale.items())
    passed = not output.get('error') and kept and archived and archived_tracks == set(expected_stale)
    return dict(name=name, passed=passed, active=active, archive=dict(archive), error=output.get('error'))


def execute(args, protocol, history, questions):
    encoder = get_encoder(args.encoder)
    cases = prepare(history, questions, encoder, hybrid=args.hybrid)
    print('LoCoMo questions with a marked source:', sum(bool(set(c['sources']) & set(c['item']['evidence']))
                                                        for c in cases), '/', len(cases), flush=True)
    write_json(args.output/'retrieval.json', dict(protocol=protocol, cases=cases))
    model = DcuModel(args.model_dir, args.output/'receipts')
    state_plans = STATE_CASES + FRESH_STATE_CASES if args.grounded else STATE_CASES
    controlled = [dict(sessions=[(1, '2026-01-01', [dict(role='user', content=case[1])]),
                                 (2, '2026-01-02', [dict(role='user', content=case[2])])]) for case in state_plans]
    outputs = run_writes(args, cases + controlled, model, encoder)
    profiles = outputs[:len(cases)]
    controlled_scores = [state_score(plan, output) for plan, output in zip(state_plans, outputs[len(cases):], strict=True)]
    write_json(args.output/'profiles.json', dict(protocol=protocol, profiles=profiles))
    write_json(args.output/'state_cases.json', dict(cases=controlled_scores))
    prompts = []
    for case, output in zip(cases, profiles, strict=True):
        states = format_states(output['profile'], case['speaker'])
        original = case['context'] + '\nQuestion: ' + case['item']['question']
        augmented = case['context'] + '\nState notes:\n' + states + '\nQuestion: ' + case['item']['question'] if states else original
        prompts.extend((original, augmented))
        output['states'] = states
    answers = iter(model.generate_many(READER, prompts, ANSWER_LIMIT, BATCH_SIZE))
    qa_class, score = author_scorer()
    rows = []
    for case, profile in zip(cases, profiles, strict=True):
        q = case['item']
        label = qa_class(question=q['question'], answer=str(q['answer']), evidence=q['evidence'], category=q['category'])
        scored = {}
        for arm in ('raw', 'cupmem'):
            answer = next(answers)
            scored[arm] = dict(answer=answer, f1=score(answer, label, False)[1]['f1'])
        rows.append(dict(namespace=case['namespace'], index=case['index'], category=q['category'],
                         question=q['question'], reference=q['answer'], evidence=q['evidence'],
                         sources=case['sources'], states=profile['states'], error=profile.get('error'), arms=scored))
    summary = {arm: 100 * mean(r['arms'][arm]['f1'] for r in rows) for arm in ('raw', 'cupmem')}
    deltas = [r['arms']['cupmem']['f1'] - r['arms']['raw']['f1'] for r in rows]
    summary.update(n=len(rows), with_states=sum(bool(r['states']) for r in rows), errors=sum(bool(r['error']) for r in rows),
                   improved=sum(d > 1e-12 for d in deltas), worsened=sum(d < -1e-12 for d in deltas),
                   tied=sum(abs(d) <= 1e-12 for d in deltas), generated=model.fresh, batches=model.fresh_batches,
                   state_checks_passed=sum(r['passed'] for r in controlled_scores), state_checks=len(controlled_scores))
    if args.grounded:
        summary.update(repeated_state_checks_passed=sum(r['passed'] for r in controlled_scores[:len(STATE_CASES)]),
                       fresh_state_checks_passed=sum(r['passed'] for r in controlled_scores[len(STATE_CASES):]))
    write_json(args.output/'results.json', dict(protocol=protocol, cases=rows, state_cases=controlled_scores, summary=summary))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkout', type=Path, default=cupmem_adapter.DEFAULT_CHECKOUT)
    parser.add_argument('--dependencies', type=Path, default=cupmem_adapter.DEFAULT_DEPENDENCIES)
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--hybrid', action='store_true')
    parser.add_argument('--grounded', action='store_true')
    args = parser.parse_args()
    plan, histories, selected = register(args.output, hybrid=args.hybrid, grounded=args.grounded)
    if not args.prepare_only:
        if args.encoder is None or args.model_dir is None:
            parser.error('A model and an encoder are required for scoring')
        execute(args, plan, histories, selected)

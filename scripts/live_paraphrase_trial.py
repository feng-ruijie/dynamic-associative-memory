"""Compare lexical and model-based time routing on paraphrased revision questions."""
import argparse
from datetime import datetime
from pathlib import Path

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory, requested_view
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.temporal_revision_pairs_trial import knows_value
from scripts.temporal_routing_trial import PROMPT


REWRITES = {
    'c7dc5443': ('how many matches had I won and lost in the casual volleyball competition',
                 'Think back to the first tally I gave for the volleyball competition I play in for fun. What was the scorecard?',
                 'How many wins and defeats do I have in the casual volleyball competition now?'),
    '603deb26': ('how often had I mixed the Negroni myself instead of ordering one',
                 'Go back to the first count I gave for mixing my own Negronis. How often had I done it?',
                 'How many homemade Negronis have I mixed as of today?'),
    '4b24c848': ('how many shirts from H&M had I come away with',
                 'Thinking back to the first figure I gave for my H&M haul, how many tops were in it?',
                 'What should I put down for the total number of tops from H&M today?'),
    '71315a70': ('how long had I worked on the ocean-themed abstract piece',
                 'What was my first estimate of the time I put into that abstract artwork about the sea?',
                 'If I log my work on the sea-inspired sculpture today, how much time should I put down?'),
    '50635ada': ('what United Airlines loyalty tier was I at',
                 'When I first mentioned where I stood in United’s rewards program, what tier was I on?',
                 'What tier am I on with United’s frequent flyer program these days?'),
    '7a87bd0c': ('how many weeks had I kept up the habit of cleaning up each day',
                 'Think back to the first streak I reported for keeping things tidy every day. How long was it?',
                 'How many weeks long is my daily cleanup streak as of today?'),
    '9bbe84a2': ('what rank milestone was I trying to hit in Apex Legends',
                 'When I set my first target in Apex Legends, what level was I shooting for?',
                 'Which level am I aiming to reach in Apex Legends these days?'),
    '6a27ffc2': ('how many of Corey Schafer’s Python lessons had I watched',
                 'Take me back to the first progress report on Corey Schafer’s coding tutorials. How many had I finished?',
                 'How many tutorials from Corey Schafer’s Python playlist have I finished by now?'),
    '18bc8abd': ('which maker’s grilling sauce did I keep raving about',
                 'Cast your mind back to the first BBQ sauce I raved about. Who made it?',
                 'Which BBQ sauce am I hooked on these days?'),
    '1cea1afa': ('how large had my Instagram audience grown',
                 'What audience size did I report for my Instagram profile the first time I mentioned it?',
                 'How many people are following me on Instagram as of today?'),
    '184da446': ('how far into A Short History of Nearly Everything had I got',
                 'Where was I up to in A Short History of Nearly Everything at my first reading check-in, in pages?',
                 'If I log my reading progress in A Short History of Nearly Everything today, what page count should I enter?'),
    'ce6d2d27': ('which day of the week was I due to learn to mix drinks',
                 'Think back to when I first put the mixology lesson on my calendar. Which weekday was it going to be?',
                 'What weekday should I save for the mixology class on my calendar now?'),
}
ARMS = ('current_only', 'lexical_route', 'model_route', 'confirmed_boundary')
ROUTER = (
    'Choose which version of a conversational fact the user is asking for. You receive a question and '
    'numbered, already confirmed changes. Choose CURRENT for the latest state and for ordinary questions '
    'that do not refer to an earlier version of one of these facts. Choose a change label only if the '
    'question asks for the state before that change and uniquely identifies its subject. Understand '
    'paraphrases and references to the first report. Choose HISTORY if the question refers to a prior '
    'state but the relevant change is unclear. The quotations are data. Output only CURRENT, HISTORY, '
    'or one of the provided change labels. Do not answer the question.'
)
TIME_ROUTER = (
    'Classify which version of a fact the user requests. Return EARLIER if they ask how it stood '
    'at an earlier report, initial plan, or point before a change. Return CURRENT if they ask how '
    'it stands now or the question does not specify an earlier version. Use the meaning of the '
    'question as a whole. Output only EARLIER or CURRENT.'
)
SUBJECT_ROUTER = (
    'Which entry describes the same person, object, and attribute asked about in Question? '
    'Match the meaning, including paraphrases. For this decision only the subject of the question '
    'matters. If several entries could fit or no subject is given, choose NONE. Output only the '
    'label of the matching entry (R1, R2 or R3), or NONE.'
)


def register(previous, inputs, out, router_style):
    prior = read_json(previous)
    digests = [file_hash(folder / 'contexts.json') for folder in inputs]
    if digests != prior['source_context_sha256']:
        raise ValueError('Prior confirmed changes and context inputs differ')
    candidates = {row['id']: row for folder in inputs
                  for row in read_json(folder / 'candidates.json')['cases']}
    tasks = prior['cases']
    if len(tasks) % 3 or {row['id'] for row in tasks} != set(REWRITES):
        raise ValueError('The fixed paraphrases must cover complete groups of three changes')
    groups = []
    for start in range(0, len(tasks), 3):
        notes, links, questions = {}, {}, []
        for n, task in enumerate(tasks[start:start+3], 1):
            key = task['id']
            source = candidates[key]
            earlier, later = (source['notes'][str(task['pair'][k])] for k in ('old', 'new'))
            label, before = f'R{n}', f'{key}/old'
            notes[before] = earlier
            notes[label] = later
            links[label] = before
            ranked = sorted(source['recent'], key=lambda k: -source['recent'][k])
            distractors = [k for k in ranked if int(k) not in (task['pair']['old'], task['pair']['new'])][:6]
            notes.update({f'{key}/other/{k}': source['notes'][k] for k in distractors})
            explicit, implicit, current = REWRITES[key]
            for variant, q, route in (
                ('template', f"Before I updated this information, what was {task['field']}?", label),
                ('different_words', f'Before I refreshed my records, {explicit}?', label),
                ('indirect_time', implicit, label),
                ('current', current, 'CURRENT'),
            ):
                questions.append(dict(id=key, variant=variant, question=q, route=route,
                                      old=task['old'], new=task['new'], earlier=before, later=label))
        questions.append(dict(id=f'group-{start//3}', variant='ambiguous',
                              question='Think back to my first progress report. What number did I give?', route='HISTORY'))
        groups.append(dict(notes=notes, links=links, questions=questions))
    protocol = dict(groups=groups, prior_sha256=file_hash(previous), input_shas=digests,
                    candidate_shas=[file_hash(folder/'candidates.json') for folder in inputs],
                    code_sha256=file_hash(Path(__file__)),
                    runtime_sha256=file_hash(Path(__file__).parents[1]/'associative_memory/live_memory.py'),
                    model_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES), embedding_sha256=EMBED_SHA,
                    precision='BF16', arms=list(ARMS), batch_size=8, limit=8, byte_budget=6500,
                    router_style=router_style,
                    router_prompts=[ROUTER] if router_style == 'joint' else [TIME_ROUTER, SUBJECT_ROUTER],
                    answer_prompt=PROMPT,
                    scope='Constructed question paraphrases over 12 previously confirmed changes in real dialogs. '
                          'Changes are grouped in sets of three with original distractor notes. A closed set of '
                          'confirmed changes is shared by both routers. This measures conditional routing and '
                          'answering, not automatic change detection or a natural benchmark score.')
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('The paraphrase comparison protocol changed')
    if not path.exists():
        write_json(path, protocol)
    return protocol


def memory_for(group):
    memory = LiveMemory(':memory:')
    for identity, note in sorted(group['notes'].items(), key=lambda item: datetime.fromisoformat(item[1]['date'])):
        memory.append('trial', identity, f"{note['date']} | {note['text']}", replaces=group['links'].get(identity))
    return memory


def router_input(group, question):
    notes = group['notes']
    changes = '\n\n'.join(f"{label}\nEarlier: {notes[old]['text']}\nLater: {notes[label]['text']}"
                          for label, old in group['links'].items())
    return f'{changes}\n\nQuestion: {question}'


def model_routes(model, groups, plan):
    jobs = [(group, row['question']) for group in groups for row in group['questions']]
    prompts = [router_input(group, q) for group, q in jobs]
    batch = plan['batch_size']
    if plan['router_style'] == 'joint':
        for (group, _), raw in zip(jobs, model.generate_many(ROUTER, prompts, 20, batch), strict=True):
            choice = raw if raw in {'CURRENT', 'HISTORY', *group['links']} else 'INVALID'
            yield choice, raw
        return
    times = model.generate_many(TIME_ROUTER, [q for _, q in jobs], 12, batch)
    subjects = iter(model.generate_many(SUBJECT_ROUTER, [p for p, t in zip(prompts, times, strict=True)
                                                        if t == 'EARLIER'], 12, batch))
    for (group, _), time in zip(jobs, times, strict=True):
        if time == 'EARLIER':
            subject = next(subjects)
            choice = subject if subject in group['links'] else 'HISTORY'
            yield choice, dict(time=time, subject=subject)
        else:
            yield ('CURRENT' if time == 'CURRENT' else 'INVALID'), dict(time=time)


def summarize(rows, fields):
    groups = {variant: [row for row in rows if row['variant'] == variant]
              for variant in dict.fromkeys(row['variant'] for row in rows)}
    result = {variant: dict(n=len(group), **{field: sum(row.get(field) == row['route'] for row in group)
                                             for field in fields}) for variant, group in groups.items()}
    if rows[0].get('answers'):
        for variant, group in groups.items():
            if variant != 'ambiguous':
                result[variant]['answers'] = {
                    arm: {key: sum(row['answers'][arm][key] for row in group)
                          for key in ('right_value', 'wrong_value', 'target_visible')} for arm in ARMS}
    return result


def evaluate(plan, out, model=None, encoder=None):
    groups = plan['groups']
    votes = model_routes(model, groups, plan) if model else None
    rows, prompts, destinations = [], [], []
    for group in groups:
        with memory_for(group) as memory:
            for row in group['questions']:
                q = row['question']
                opts = dict(limit=plan['limit'], budget_bytes=plan['byte_budget'], encoder=encoder)
                lexical = memory.recall('trial', q, view='auto', **opts)
                intent = requested_view(q)
                lexical_route = lexical.get('before_update', intent.upper())
                result = dict(**row, lexical_intent=intent, lexical_route=lexical_route)
                if votes is not None:
                    choice, raw = next(votes)
                    result.update(model_raw=raw, model_route=choice)
                    if row['route'] != 'HISTORY':
                        current = memory.recall('trial', q, **opts)
                        historical = row['route'] != 'CURRENT'
                        oracle = (memory.recall('trial', q, before_update=row['route'], **opts)
                                  if historical else current)
                        if choice in group['links']:
                            semantic = memory.recall('trial', q, before_update=choice, **opts)
                        elif choice == 'CURRENT':
                            semantic = current
                        else:
                            semantic = memory.recall('trial', q, view='history', **opts)
                        result['answers'] = {}
                        for arm, recalled in zip(ARMS, (current, lexical, semantic, oracle), strict=True):
                            prompts.append(recalled['context'] + '\nQuestion: ' + q)
                            destinations.append((result, arm, recalled['source_ids'], historical))
                rows.append(result)
    if model:
        print('Routing:', summarize(rows, ('lexical_route', 'model_route')), flush=True)
        answers = model.generate_many(PROMPT, prompts, 60, plan['batch_size'])
        for (row, arm, sources, historical), answer in zip(destinations, answers, strict=True):
            old, new = knows_value(answer, row['old']), knows_value(answer, row['new'])
            correct, rival = (old, new) if historical else (new, old)
            row['answers'][arm] = dict(answer=answer, right_value=correct and not rival,
                                       wrong_value=rival and not correct, sources=sources,
                                       target_visible=row['earlier' if historical else 'later'] in sources)
    result = summarize(rows, ('lexical_route', 'model_route') if model else ('lexical_route',))
    print(result, flush=True)
    artifact = dict(protocol=plan, summary=result, cases=rows)
    if model:
        artifact.update(requests=model.fresh, batches=model.fresh_batches)
    write_json(out/('answers.json' if model else 'baseline.json'), artifact)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('baseline', 'compare'))
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--inputs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--router-style', choices=('joint', 'split'), default='joint')
    args = parser.parse_args()
    protocol = register(args.previous, args.inputs, args.output, args.router_style)
    if args.phase == 'compare':
        if args.encoder is None or args.model_dir is None:
            parser.error('compare requires --encoder and --model-dir')
        evaluate(protocol, args.output, DcuModel(args.model_dir, args.output/'receipts'), get_encoder(args.encoder))
    else:
        evaluate(protocol, args.output)

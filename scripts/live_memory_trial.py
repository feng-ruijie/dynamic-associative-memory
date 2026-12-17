"""Compare incremental append, topic carry-over, and explicit or inferred corrections."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

from associative_memory.cli import read_json, write_json
from associative_memory.full_demo import answer_metrics
from associative_memory.live_memory import LiveMemory, render_turn
from associative_memory.model_cache import canonical


ARMS = ('append_only', 'topic_only', 'explicit_revision', 'inferred_revision')
MODEL_REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
SHARD_HASHES = ('26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61',
                'cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188')
ANSWER_PROMPT = ('Use the user turns to answer the question. Pay attention to their order and explicit changes. '
                 'For current facts, use the latest confirmed detail. For original facts, use the first one. '
                 'A hypothetical proposal does not change a fact. Give just the short requested value. '
                 'When the turns do not support an answer, say Unknown.')
REVISION_PROMPT = ('Decide whether the new message explicitly corrects a fact in exactly one existing turn. '
                   'A proposal, another entity, or another attribute of the same entity is a separate fact. '
                   'If it replaces a specific previous turn, output exactly that bracketed turn ID without brackets. '
                   'If it adds a fact, is hypothetical, or the correction target is unclear, output NONE.')


SCENARIOS = (
    ('Atlas rollout', 'launch day', 'Friday', 'Monday', 'coordinator', 'Maya', 'Atlas lab visit', True),
    ('Birch shipment', 'departure time', '09:15', '11:40', 'carrier', 'Northline', 'Birch returns', False),
    ('Cedar rehearsal', 'room', 'Studio 2', 'Studio 5', 'director', 'Eli', 'Cedar workshop', True),
    ('Delta inspection', 'inspection date', 'May 12', 'May 19', 'inspector', 'Nina', 'Delta repairs', False),
    ('Elm seminar', 'check-in desk', 'Desk A', 'Desk D', 'organizer', 'Omar', 'Elm showcase', True),
    ('Flint survey', 'questionnaire version', 'V2', 'V4', 'reviewer', 'Iris', 'Flint audit', False),
    ('Grove archive', 'storage shelf', 'Shelf 11', 'Shelf 22', 'custodian', 'Sam', 'Grove gallery', True),
    ('Harbor race', 'starting gate', 'Gate 3', 'Gate 8', 'marshal', 'Jonah', 'Harbor festival', False),
    ('Indigo release', 'release month', 'April', 'June', 'review lead', 'Zoe', 'Indigo preview', True),
    ('Juniper delivery', 'pickup lot', 'Lot C', 'Lot F', 'dispatcher', 'Luca', 'Juniper fitting', False),
    ('Kite recital', 'opening time', '18:20', '19:10', 'host', 'Ada', 'Kite rehearsal', True),
    ('Linden field trip', 'meeting point', 'West entrance', 'North entrance', 'supervisor', 'Ravi', 'Linden cleanup', False),
)


def fixture():
    scenes = []
    for index, (name, attr, old, new, side, owner, other, implicit) in enumerate(SCENARIOS):
        topic = f'{name} {attr}'
        title = f'{name} {side}'
        correction = (f'Correction to the last plan: change the {attr} to {new}.' if implicit else
                      f'Correction: the {attr} for {name} is {new}.')
        events = [dict(id='t01', topic=title, text=f'The {side} for {name} is {owner}.', replaces=None),
                  dict(id='t02', topic=f'{other} {attr}', text=f'The {attr} for {other} is still unconfirmed.', replaces=None),
                  dict(id='t03', topic=topic, text=f'The {attr} for {name} is {old}.', replaces=None),
                  dict(id='t04', topic='' if implicit else topic, text=correction, replaces='t03'),
                  dict(id='t05', topic=topic, text=f'What if the {attr} for {name} were {old} again? '
                       'It is only a suggestion. Keep the confirmed plan.', replaces=None)]
        checks = [dict(kind='before', after='t03', question=f'What is the current {attr} for {name}?',
                       view='current', answer=old, gold='t03', stale=[]),
                  dict(kind='updated', after='t05', question=f'What is the current {attr} for {name}?',
                       view='current', answer=new, gold='t04', stale=['t03']),
                  dict(kind='history', after='t05', question=f'What was the original {attr} for {name}?',
                       view='history', answer=old, gold='t03', stale=[]),
                  dict(kind='other_fact', after='t05', question=f'Who is the {side} for {name}?',
                       view='current', answer=owner, gold='t01', stale=[])]
        if index % 2 == 0:
            events.append(dict(id='t06', topic='', text=f'Final decision: restore the {attr} for {name} to {old}. '
                                f'This supersedes the current value of {new}.', replaces='t04'))
            checks.append(dict(kind='updated_twice', after='t06', question=f'What is the current {attr} for {name}?',
                               view='current', answer=old, gold='t06', stale=['t03', 't04']))
        scenes.append(dict(id=f's{index+1:02}', implicit=implicit, events=events, checks=checks))
    return scenes


def file_hash(path):
    result = sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


class DcuModel:
    def __init__(self, source, receipts):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        for index, expected in enumerate(SHARD_HASHES, 1):
            file = source / f'model.safetensors-{index:05}-of-00002.safetensors'
            if not file.with_name(file.name + '.sha256-' + expected).exists() and file_hash(file) != expected:
                raise ValueError('Model weights differ from the pinned revision')
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(source, local_files_only=True, device_map={'': 0},
                                  dtype=torch.bfloat16, attn_implementation='eager').eval()
        self.device = next(self.model.parameters()).device
        if self.device.type != 'cuda':
            raise ValueError('Expected generation on the accelerator')
        self.receipts = receipts
        receipts.mkdir(exist_ok=True)
        self.fresh = 0
        self.fresh_batches = 0

    def generate(self, prompt, question, output_limit):
        request = dict(prompt=prompt, question=question, limit=output_limit, model_revision=MODEL_REVISION)
        path = self.receipts / (sha256(canonical(request).encode()).hexdigest() + '.json')
        if path.exists():
            result = read_json(path)
            if result['request'] != request:
                raise ValueError('Saved answer does not match its inputs')
            return result['answer']
        messages = [dict(role='system', content=prompt), dict(role='user', content=question)]
        encoded = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                  enable_thinking=False, return_dict=True, return_tensors='pt').to(self.device)
        start = perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(**encoded, do_sample=False, max_new_tokens=output_limit,
                                         pad_token_id=self.tokenizer.eos_token_id)
        self.torch.cuda.synchronize()
        answer = self.tokenizer.decode(result[0, encoded['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        temporary = path.with_suffix('.tmp')
        write_json(temporary, dict(request=request, answer=answer, seconds=round(perf_counter()-start, 3)))
        temporary.replace(path)
        self.fresh += 1
        self.fresh_batches += 1
        return answer

    def generate_many(self, prompt, questions, output_limit, batch_size):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if batch_size == 1:
            return [self.generate(prompt, question, output_limit) for question in questions]
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        unique = list(dict.fromkeys(questions))
        answers = {}
        already_generated = self.fresh
        for start in range(0, len(unique), batch_size):
            group = unique[start:start+batch_size]
            request = dict(prompt=prompt, questions=group, limit=output_limit, model_revision=MODEL_REVISION,
                           padding='left', mode='batched_greedy')
            receipt = self.receipts / (sha256(canonical(request).encode()).hexdigest() + '.json')
            if receipt.exists():
                saved = read_json(receipt)
                if saved['request'] != request or len(saved['answers']) != len(group):
                    raise ValueError('Saved batch does not match its ordered inputs')
                answers.update(zip(group, saved['answers']))
                continue
            messages = [[dict(role='system', content=prompt), dict(role='user', content=q)] for q in group]
            rendered = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                        enable_thinking=False) for m in messages]
            encoded = self.tokenizer(rendered, add_special_tokens=False, padding=True, return_tensors='pt').to(self.device)
            begin = perf_counter()
            with self.torch.inference_mode():
                result = self.model.generate(**encoded, do_sample=False, max_new_tokens=output_limit,
                                             pad_token_id=self.tokenizer.pad_token_id)
            self.torch.cuda.synchronize()
            generated = [text.strip() for text in self.tokenizer.batch_decode(
                result[:, encoded['input_ids'].shape[1]:], skip_special_tokens=True)]
            temporary = receipt.with_suffix('.tmp')
            write_json(temporary, dict(request=request, answers=generated, seconds=round(perf_counter()-begin, 3)))
            temporary.replace(receipt)
            answers.update(zip(group, generated))
            self.fresh += len(group)
            self.fresh_batches += 1
            print(f'Generated batch of {len(group)}; {self.fresh-already_generated}/{len(unique)} new responses', flush=True)
        return [answers[question] for question in questions]


def evaluate(model, scenes):
    observed = []
    revision_trials = []
    with ExitStack() as stack:
        memories = {a: stack.enter_context(LiveMemory(':memory:')) for a in ARMS}
        for scene in scenes:
            lane = scene['id']
            for event in scene['events']:
                correct = event['replaces']
                active = memories['inferred_revision'].turns(lane)
                replaced = {r['replaces'] for r in active}
                options = [r for r in active if r['turn_id'] not in replaced]
                inferred = None
                if options:
                    evidence = '\n'.join(render_turn(r) for r in options)
                    vote = model.generate(REVISION_PROMPT, evidence + '\nNew message: ' + event['text'], 24)
                    answer_id = vote.strip().strip('[]').strip()
                    inferred = answer_id if answer_id in {r['turn_id'] for r in options} else None
                    revision_trials.append(dict(scene=scene['id'], turn=event['id'], implicit=not bool(event['topic']),
                                                expected=correct, guessed=inferred, raw=vote))
                old = {r['turn_id']:r for r in memories['explicit_revision'].turns(lane)}
                inherited = event['topic'] or (old[correct]['topic'] if correct else '')
                cutoffs = {}
                for arm, memory in memories.items():
                    linked = correct if arm == 'explicit_revision' else inferred if arm == 'inferred_revision' else None
                    topic = inherited if arm == 'topic_only' else event['topic']
                    cutoffs[arm] = memory.append(lane, event['id'], event['text'], topic=topic, replaces=linked)
                if len(set(cutoffs.values())) != 1:
                    raise ValueError('Comparison arms have different turn numbers')
                for check in scene['checks']:
                    if check['after'] != event['id']:
                        continue
                    results = {}
                    for arm, memory in memories.items():
                        got = memory.recall(lane, check['question'], view=check['view'],
                                            as_of=cutoffs[arm], limit=6, budget_bytes=1800)
                        answer = model.generate(ANSWER_PROMPT, got['context'] + '\nQuestion: ' + check['question'], 40)
                        results[arm] = dict(answer=answer, sources=got['source_ids'],
                            context_hash=got['context_hash'], as_of=got['as_of'],
                            contains_evidence=check['gold'] in got['source_ids'],
                            contains_stale=bool(set(check['stale']) & set(got['source_ids'])),
                            **answer_metrics(answer, [check['answer']]))
                    observed.append(dict(scene=scene['id'], **check, arms=results))
            for row in (r for r in observed if r['scene'] == scene['id']):
                for arm, memory in memories.items():
                    saved = row['arms'][arm]
                    got = memory.recall(lane, row['question'], view=row['view'], as_of=saved['as_of'],
                                        limit=6, budget_bytes=1800)
                    if saved['context_hash'] != got['context_hash']:
                        raise ValueError('Appending future turns changed a past recall')
            print(scene['id'], 'all checkpoints verified;', model.fresh, 'new model requests', flush=True)
    return observed, revision_trials


def summarize(rows):
    groups = {'all': rows, **{k: [r for r in rows if r['kind'] == k] for k in sorted({r['kind'] for r in rows})}}
    return {name: {arm: dict(n=len(group), exact=sum(r['arms'][arm]['exact_match'] for r in group),
                             f1=100*mean(r['arms'][arm]['char_f1'] for r in group),
                             evidence=sum(r['arms'][arm]['contains_evidence'] for r in group),
                             stale=sum(r['arms'][arm]['contains_stale'] for r in group)) for arm in ARMS}
            for name, group in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    scenes = fixture()
    plan = dict(scenarios=scenes, arms=list(ARMS), code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path(__file__).parents[1] / 'associative_memory/live_memory.py'),
                model='Qwen3.5-4B', revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES),
                dtype='bfloat16', temperature=0, limit=6, budget_bytes=1800,
                scope='Synthetic sequential user facts and corrections. Evidence at each checkpoint is frozen '
                      'before later user turns are appended. History queries explicitly request history.')
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / 'protocol.json'
    if protocol.exists() and read_json(protocol) != plan:
        raise ValueError('The registered timeline experiment changed')
    if not protocol.exists():
        write_json(protocol, plan)
    print(len(scenes), 'scenarios;', sum(len(s['checks']) for s in scenes), 'evaluation checkpoints', flush=True)
    if args.prepare_only:
        return
    model = DcuModel(args.model_dir, args.output / 'receipts')
    rows, revisions = evaluate(model, scenes)
    summary = summarize(rows)
    correction = dict(expected=sum(r['expected'] is not None for r in revisions),
                      exact_links=sum(r['expected'] is not None and r['expected'] == r['guessed'] for r in revisions),
                      false_updates=sum(r['guessed'] is not None and r['guessed'] != r['expected'] for r in revisions),
                      fresh_model_calls=model.fresh)
    write_json(args.output / 'scores.json', dict(protocol=plan, summary=summary, cases=rows,
               revision_checks=revisions, corrections=correction))
    print(summary, correction, flush=True)


if __name__ == '__main__':
    main()

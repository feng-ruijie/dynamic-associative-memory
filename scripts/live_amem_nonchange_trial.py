"""Run upstream A-MEM writes, evolution and query expansion on frozen MemConflict prefixes."""
import argparse
import ast
from collections import Counter, defaultdict
import contextlib
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import groupby, islice, zip_longest
import json
from pathlib import Path
import random
import re
import sys
from time import perf_counter
from types import ModuleType, SimpleNamespace
from typing import Optional

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import render_turn
from scripts.live_automatic_links_trial import get_reader
from scripts.live_memory_trial import file_hash
from scripts.live_nonchange_baseline import COHORT_SHA, DATA_SHA, load_sample, pack, reader_pins, score


REVISION = 'f9a173dec325d84fcc97e7828775c7b241c33466'
SOURCES = {'memory_layer.py': 'dd8f871da00a57a2218de63ba9792336dd5bf040ec4502beaea22739bd865d3c',
           'test_advanced.py': 'e6c7bc249f5f57aba4c62fe3b96dfa95fb77e1540008726f937fc1c136aedcee'}
EMBEDDING_WEIGHTS = '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'
EMBEDDING_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CHUNK_TOKENS = 232
WRITE_BATCH = 24
RETRIEVE_K = 10
SYSTEM = 'You must respond with a JSON object.'
LIMITS = {'analysis': 160, 'evolution': 384, 'query': 64}


def fail_external(*args, **kwargs):
    raise RuntimeError('A-MEM is configured for the local DCU transport only')


def upstream_modules(source):
    if any(file_hash(source / name) != digest for name, digest in SOURCES.items()):
        raise ValueError('The author sources differ from the pinned repository revision')
    unavailable = ModuleType('litellm')
    unavailable.completion = fail_external
    sys.modules['litellm'] = unavailable
    spec = spec_from_file_location('amem_upstream', source / 'memory_layer.py')
    memory = module_from_spec(spec)
    spec.loader.exec_module(memory)
    evaluator = source / 'test_advanced.py'
    tree = ast.parse(evaluator.read_text(encoding='utf-8'))
    body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'advancedMemAgent']
    namespace = dict(Optional=Optional, random=random, json=json, LLMController=memory.LLMController,
                     AgenticMemorySystem=memory.AgenticMemorySystem)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(evaluator), 'exec'), namespace)
    return memory, namespace['advancedMemAgent']


def make_chunks(notes, tokenizer):
    chunks = []
    for _, group in groupby(enumerate(notes, 1), key=lambda item: item[1]['session']):
        session = list(group)
        enc = tokenizer([row['text'] for _, row in session], add_special_tokens=False, truncation=False,
                        verbose=False, return_length=True)
        selected, used = [], 0

        def finish():
            last, note = selected[-1]
            return dict(id=f"{note['session']}/block/{last}", seq=last, session=note['session'],
                        timestamp=str(note['date']), content='\n'.join(row['text'] for _, row in selected),
                        sources=[row['id'] for _, row in selected])

        for item, width in zip(session, enc['length'], strict=True):
            if selected and used + width > CHUNK_TOKENS:
                chunks.append(finish())
                selected, used = [], 0
            selected.append(item)
            used += width
        if selected:
            chunks.append(finish())
    if [s for c in chunks for s in c['sources']] != [n['id'] for n in notes]:
        raise ValueError('A-MEM note packing changed the visible messages')
    return chunks


class Captured(BaseException):
    """Pause an upstream call before it updates memory state."""

    def __init__(self, prompt, schema):
        self.prompt, self.schema = prompt, schema


class Transport:
    def __init__(self):
        self.replies = {}

    def get_completion(self, prompt, response_format, temperature=0.7):
        if prompt not in self.replies:
            raise Captured(prompt, response_format['json_schema']['schema'])
        return self.replies[prompt]


def capture(call):
    try:
        call()
    except Captured as request:
        return request
    raise ValueError('Expected an upstream model request')


class StructuredReader:
    def __init__(self, reader, receipts):
        self.reader, self.root = reader, receipts
        self.root.mkdir(exist_ok=True)
        self.reader.tokenizer.padding_side = 'left'
        self.grammar_tokens = None
        self.metrics = defaultdict(Counter)

    @staticmethod
    def complete_json(text, schema):
        stripped = text.strip()
        if stripped.startswith('```') and stripped.endswith('```'):
            stripped = stripped.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
        try:
            obj = json.loads(stripped)
        except ValueError:
            return None
        if not isinstance(obj, dict) or not set(schema.get('required', ())) <= obj.keys():
            return None
        def matches(value, spec):
            if spec.get('type') == 'array':
                return isinstance(value, list) and all(matches(item, spec.get('items', {})) for item in value)
            expected = {'string': str, 'integer': int, 'boolean': bool}.get(spec.get('type'))
            return expected is None or type(value) is expected
        return stripped if all(matches(obj[k], v) for k, v in schema['properties'].items() if k in obj) else None

    def generate(self, requests, stage):
        if not requests:
            return {}
        schema = requests[0].schema
        if any(request.schema != schema for request in requests):
            raise ValueError('Expected the same upstream schema in a batch')
        reader = self.reader
        prompts = list(dict.fromkeys(request.prompt for request in requests))
        replies = {}
        for left in range(0, len(prompts), WRITE_BATCH):
            group = prompts[left:left + WRITE_BATCH]
            request = dict(stage=stage, schema=schema, system=SYSTEM, messages=group, max_output=LIMITS[stage])
            key = sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            path = self.root / f'{key}.json'
            if path.is_file():
                saved = read_json(path)
                if saved['request'] != request:
                    raise ValueError('A cached A-MEM model request changed')
            else:
                start = perf_counter()
                inputs = [reader.tokenizer.apply_chat_template([dict(role='system', content=SYSTEM),
                          dict(role='user', content=p)], tokenize=False, add_generation_prompt=True,
                          enable_thinking=False) for p in group]
                batch = reader.tokenizer(inputs, padding=True, add_special_tokens=False, return_tensors='pt').to(reader.device)
                sizes = batch['attention_mask'].sum(dim=1).tolist()
                if max(sizes) > 8192:
                    raise ValueError('An upstream construction request exceeds 8,192 tokens')
                texts = reader.generate_many(SYSTEM, group, LIMITS[stage], WRITE_BATCH)
                accepted = [self.complete_json(text, schema) for text in texts]
                incomplete = [i for i, text in enumerate(accepted) if text is None]
                extra_outputs = []
                if incomplete:
                    tools_batch = {k: v[incomplete] for k, v in batch.items()}
                    extra_outputs = self.generate_constrained(tools_batch, schema, LIMITS[stage])
                    for i, text in zip(incomplete, extra_outputs, strict=True):
                        accepted[i] = text
                counts = [len(v) for v in reader.tokenizer([*texts, *extra_outputs], add_special_tokens=False).input_ids]
                for i in incomplete:
                    sizes[i] *= 2
                saved = dict(request=request, answers=accepted, input=sizes, output=counts,
                             fallback=len(incomplete), seconds=perf_counter()-start)
                write_json(path.with_suffix('.tmp'), saved)
                path.with_suffix('.tmp').replace(path)
                self.metrics[stage]['fresh_requests'] += len(group)
            for prompt, reply, tokens in zip(group, saved['answers'], saved['input'], strict=True):
                replies[prompt] = (reply, tokens)
            self.metrics[stage].update(requests=len(group), input_tokens=sum(saved['input']),
                                       output_tokens=sum(saved['output']), seconds=saved['seconds'],
                                       fallback=saved.get('fallback', 0))
            if stage == 'analysis' and (left < WRITE_BATCH or left % (WRITE_BATCH * 10) == 0 or left + len(group) == len(prompts)):
                print('AMEM_ANALYSIS', left + len(group), len(prompts), flush=True)
        return replies

    def generate_constrained(self, batch, schema, limit):
        # lm-format-enforcer 0.11 uses the Transformers 4 location of this class.
        from transformers import tokenization_utils, PreTrainedTokenizerBase
        tokenization_utils.PreTrainedTokenizerBase = PreTrainedTokenizerBase
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn,
        )

        reader = self.reader
        if self.grammar_tokens is None:
            self.grammar_tokens = build_token_enforcer_tokenizer_data(reader.tokenizer)
        allowed = build_transformers_prefix_allowed_tokens_fn(self.grammar_tokens, JsonSchemaParser(schema))
        eos = reader.tokenizer.eos_token_id

        def stop_after_object(batch_id, sentence):
            tokens = allowed(batch_id, sentence)
            if eos in tokens:
                return [eos]
            return tokens

        with reader.torch.inference_mode():
            output = reader.model.generate(**batch, do_sample=False, max_new_tokens=limit,
                                           pad_token_id=reader.tokenizer.pad_token_id,
                                           prefix_allowed_tokens_fn=stop_after_object)
        generated = output[:, batch['input_ids'].shape[1]:]
        return reader.tokenizer.batch_decode(generated, skip_special_tokens=True)


def answer_evidence(memory, query, chunks):
    raw = memory.find_related_memories_raw(query, k=RETRIEVE_K)
    note_map = {(note.timestamp, note.content): note.id for note in memory.memories.values()}
    evidence, seen = [], set()
    for block in re.split(r'(?m)(?=^talk start time:)', raw):
        if not block:
            continue
        time, rest = block.removeprefix('talk start time:').split('memory content: ', 1)
        original = rest.split('memory context: ', 1)[0]
        note_id = note_map[time, original]
        if note_id in seen:
            continue
        seen.add(note_id)
        chunk = chunks[note_id]
        text = render_turn(dict(turn_id=note_id, seq=chunk['seq'], topic=chunk['timestamp'], content=rest.rstrip()))
        evidence.append(dict(seq=chunk['seq'], sources=chunk['sources'], text=text))
    return evidence


def run(args):
    from transformers import AutoTokenizer

    cases, histories = load_sample(args.protocol, args.data)
    if file_hash(args.embedding / 'model.safetensors') != EMBEDDING_WEIGHTS:
        raise ValueError('The original MiniLM weights changed')
    module, native = upstream_modules(args.upstream)
    tokenizer = AutoTokenizer.from_pretrained(args.embedding, local_files_only=True)
    notes = {i: make_chunks(stream, tokenizer) for i, stream in histories.items()}
    plan = dict(cohort_sha256=COHORT_SHA, data_sha256=DATA_SHA, code_sha256=file_hash(Path(__file__)),
                common_sha256=file_hash(Path('scripts/live_nonchange_baseline.py')), upstream_revision=REVISION,
                upstream_files=SOURCES, embeddings=EMBEDDING_REVISION, embedding_sha256=EMBEDDING_WEIGHTS,
                case_keys=[(c['persona'], c['session'], c['id']) for c in cases],
                raw_turns={str(i): len(stream) for i, stream in histories.items()},
                chunks={str(i): len(rows) for i, rows in notes.items()},
                limits=LIMITS, write_batch=WRITE_BATCH, chunk_max_wordpieces=CHUNK_TOKENS,
                native_retrieve_k=RETRIEVE_K, causal_snapshots=True, **reader_pins(args.model_dir))
    plan = json.loads(json.dumps(plan))
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / 'protocol.json'
    if file.exists() and read_json(file) != plan:
        raise ValueError('A-MEM setup changed after registration')
    write_json(file, plan)
    print('AMEM_REGISTERED', len(cases), 'questions', sum(plan['raw_turns'].values()),
          'user turns', sum(plan['chunks'].values()), 'chronological chunks', flush=True)

    if args.register_only:
        return
    model = get_reader(args)
    structured = StructuredReader(model, args.output / 'structured_receipts')
    controller = Transport()
    client = SimpleNamespace(llm=controller)
    persona_cases = {(c['persona'], c['boundary']): [] for c in cases}
    for c in cases:
        persona_cases[c['persona'], c['boundary']].append(c)
    native_agent = native.__new__(native)
    native_agent.retriever_llm = client
    with (args.output / 'upstream.log').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log):
            analyses = {c['content']: capture(lambda c=c: module.MemoryNote.analyze_content(c['content'], client))
                        for rows in notes.values() for c in (rows[:args.pilot] if args.pilot else rows)}
            rewrites = {c['question']: capture(lambda c=c: native_agent.generate_query_llm(c['question']))
                        for c in (cases[:2] if args.pilot else cases)}
        raw_keywords = structured.generate(list(rewrites.values()), 'query')
        controller.replies = {prompt: score[0] for prompt, score in raw_keywords.items()}
        with contextlib.redirect_stdout(log):
            keys = {question: native_agent.generate_query_llm(question) for question in rewrites}
        analysis = structured.generate(list(analyses.values()), 'analysis')
        controller.replies = {prompt: score[0] for prompt, score in analysis.items()}
        stable_analysis = dict(controller.replies)
        original_encoder = module.SentenceTransformer(str(args.embedding), device='cpu', local_files_only=True)
        cached = lru_cache(maxsize=8192)(lambda text: original_encoder.encode([text], show_progress_bar=False)[0])
        import numpy as np

        class Encoder:
            def encode(self, texts):
                return np.stack([cached(text) for text in texts])

        module.SentenceTransformer = lambda *a, **kw: Encoder()
        module.LLMController = lambda *a, **kw: client
        agents = {i: module.AgenticMemorySystem(llm_backend='ollama', llm_model='Qwen3.5-4B') for i in notes}
        lookup = {i: {c['id']: c for c in chunks} for i, chunks in notes.items()}
        rows = []
        rounds = zip_longest(*notes.values())
        if args.pilot:
            rounds = islice(rounds, args.pilot)
        for turn, batch in enumerate(rounds, 1):
            active = [(i, c) for i, c in zip(notes, batch, strict=True) if c is not None]
            with contextlib.redirect_stdout(log):
                intercepted = [capture(lambda i=i, c=c: agents[i].add_note(c['content'], time=c['timestamp'], id=c['id']))
                               for i, c in active]
            outputs = structured.generate(intercepted, 'evolution')
            controller.replies = dict(stable_analysis, **{p: result[0] for p, result in outputs.items()})
            with contextlib.redirect_stdout(log):
                for i, chunk in active:
                    agent = agents[i]
                    agent.add_note(chunk['content'], time=chunk['timestamp'], id=chunk['id'])
                    for case in persona_cases.get((i, chunk['seq']), []):
                        q = case['question']
                        if q not in keys:
                            continue
                        evidence = answer_evidence(agent, keys[q], lookup[i])
                        rows.extend(pack(case, evidence, model.tokenizer, 'amem', rewrite_input=raw_keywords[rewrites[q].prompt][1]))
            if turn == 1 or turn % 10 == 0:
                print('AMEM_EVOLVED', turn, sum(len(a.memories) for a in agents.values()), 'notes;', len(rows), 'answers packed', flush=True)
            if turn % 10 == 0:
                write_json(args.output / 'partial.json', dict(rows=rows, costs=structured.metrics, round=turn))
    if args.pilot:
        question = cases[0]
        persona = question['persona']
        evidence = answer_evidence(agents[persona], keys[question['question']], lookup[persona])
        if not pack(question, evidence, model.tokenizer, 'amem')[0]['sources']:
            raise ValueError('The pilot did not retrieve any content under the 600-token budget')
        print('AMEM_PILOT', dict(structured.metrics), dict(module.FAILURES), 'packed sources OK', flush=True)
        return
    summary = score(rows, model)
    write_json(args.output / 'results.json', dict(protocol=plan, summary=summary, rows=rows,
               creation_cost=dict(structured.metrics), failures=dict(module.FAILURES),
               stored_notes={str(i): len(a.memories) for i, a in agents.items()}))
    print('AMEM_DONE', summary, dict(module.FAILURES), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('protocol', 'data', 'upstream', 'model-dir', 'embedding', 'output'):
        p.add_argument('--'+field, type=Path, required=True)
    p.add_argument('--register-only', action='store_true')
    p.add_argument('--pilot', type=int, default=0)
    run(p.parse_args())

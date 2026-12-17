"""Run the official LightMem pipeline on frozen, causal MemConflict prefixes."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from time import perf_counter

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import render_turn
from scripts.live_automatic_links_trial import get_reader, writer_input_size
from scripts.live_memory_trial import file_hash
from scripts.live_nonchange_baseline import COHORT_SHA, DATA_SHA, load_sample, pack, reader_pins, score


REVISION = '80211869f55e9c2276a7e7f564356d6cb03b7d8c'
RETRIEVE_K = 10
# Same output ceiling as the pinned upstream LoCoMo add_locomo.py example.
WRITE_LIMIT = 16000
WRITE_BATCH = 16
SLEEP_THRESHOLD = 0.8


def conf(args):
    return {
        'pre_compress': True,
        'pre_compressor': {'model_name': 'llmlingua-2', 'configs': {
            'llmlingua_config': {'model_name': str(args.compressor), 'device_map': 'cuda', 'use_llmlingua2': True},
        }},
        'topic_segment': True, 'precomp_topic_shared': True,
        'topic_segmenter': {'model_name': 'llmlingua-2'},
        'messages_use': 'user_only', 'metadata_generate': True, 'text_summary': True,
        'memory_manager': {'model_name': 'transformers', 'configs': {
            'model': str(args.model_dir), 'max_tokens': args.write_limit, 'do_sample': False,
        }},
        'index_strategy': 'embedding', 'retrieve_strategy': 'embedding',
        'text_embedder': {'model_name': 'huggingface', 'configs': {
            'model': str(args.embedding), 'embedding_dims': 384, 'model_kwargs': {'device': 'cpu', 'local_files_only': True},
        }},
        'embedding_retriever': {'model_name': 'qdrant', 'configs': {
            'collection_name': 'nonchange', 'embedding_model_dims': 384, 'path': ':memory:',
        }},
        'update': 'offline',
        'logging': {'level': 'WARNING', 'file_enabled': False},
    }


def complete_facts(text):
    """Keep complete author-format facts when generation stops inside its list."""
    start = re.match(r'\s*(?:```(?:json)?\s*)?\{\s*"data"\s*:\s*\[', text)
    if start is None:
        return text, False
    position = start.end()
    decoder = json.JSONDecoder()
    items = []
    while position < len(text):
        position += len(text[position:]) - len(text[position:].lstrip())
        if text[position:position+1] == ']':
            if text[position+1:].lstrip().startswith('}'):
                return text, False
            break
        try:
            item, position = decoder.raw_decode(text, position)
        except ValueError:
            break
        if not isinstance(item, dict) or not isinstance(item.get('fact'), str) or type(item.get('source_id')) is not int:
            return text, False
        items.append(item)
        position += len(text[position:]) - len(text[position:].lstrip())
        if text[position:position+1] == ',':
            position += 1
    return (json.dumps({'data': items}, ensure_ascii=False), True) if items else (text, False)


def checked_facts(reply, recover_truncated=False):
    """Accept complete flat-extraction replies; preserve legitimate empty lists."""
    text, recovered = complete_facts(reply) if recover_truncated else (reply, False)
    value = text.strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', value, flags=re.DOTALL)
    parsed = json.loads(fence.group(1) if fence else value)
    items = parsed.get('data') if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise ValueError('LightMem writer returned no fact list')
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get('fact'), str)
                or not item['fact'].strip() or type(item.get('source_id')) is not int or item['source_id'] < 0):
            raise ValueError('LightMem writer returned an invalid fact or source ID')
    return text, recovered, len(items)


def write_verified_session(memory, upstream, replies, conversion):
    expected = 0
    for response, allowed in zip(replies, conversion['valid_source_ids'], strict=True):
        if response is None or not response.get('input_prompt') or not response.get('output_prompt'):
            raise ValueError('LightMem extraction failed before conversion')
        facts = response['cleaned_result']
        for fact in facts:
            if fact['source_id'] not in allowed:
                raise ValueError('LightMem fact points outside its input segment')
        expected += len(facts)
    entries = upstream.convert_extraction_results_to_memory_entries(extracted_results=replies, **conversion)
    if len(entries) != expected:
        raise ValueError(f'LightMem converted {len(entries)} entries from {expected} facts')
    memory.offline_update(entries)
    if entries:
        sample = entries[-1]
        point = memory.embedding_retriever.get(sample.id)
        if point is None or point.payload['memory'] != sample.memory:
            raise ValueError('LightMem indexed fact failed readback')
    return len(entries)


def setup(upstream, reader, batch_size, write_limit, recover_truncated):
    import transformers
    from transformers import tokenization_utils
    from transformers import tokenization_utils_fast

    tokenization_utils.PreTrainedTokenizer = transformers.PreTrainedTokenizer
    tokenization_utils_fast.PreTrainedTokenizerFast = transformers.PreTrainedTokenizerFast
    sys.path.insert(0, str(upstream / 'src'))
    import lightmem.memory.lightmem as upstream_memory
    from lightmem.factory.memory_manager.transformers import TransformersManager
    from lightmem.factory.pre_compressor.factory import PreCompressorFactory
    from lightmem.factory.text_embedder import huggingface

    calls, lock = Counter(), Lock()

    class LocalManager(TransformersManager):
        def __init__(self, config):
            self.config = config
            self.tokenizer = reader.tokenizer
            self.collect = None
            self.ready = {}

        def generate_response(self, messages, response_format=None, tools=None):
            if tools or [m['role'] for m in messages] != ['system', 'user']:
                raise ValueError('Unexpected LightMem model request')
            system, user = [m['content'] for m in messages]
            if self.collect is not None:
                with lock:
                    self.collect.add((system, user))
                return '[]', dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            if (system, user) in self.ready:
                return self.ready[system, user]
            n = writer_input_size(self.tokenizer, system, user)
            if n > 8192:
                raise ValueError('A LightMem writing request exceeds 8,192 tokens')
            with lock:
                text = reader.generate(system, user, self.config.max_tokens)
                m = len(self.tokenizer(text, add_special_tokens=False).input_ids)
                calls.update(requests=1, input_tokens=n, output_tokens=m)
            return text, dict(prompt_tokens=n, completion_tokens=m, total_tokens=n+m)

    import lightmem.factory.memory_manager.transformers as transport
    transport.TransformersManager = LocalManager
    build_compressor = PreCompressorFactory.from_config
    compressors = []

    def compressor_once(cfg):
        if not compressors:
            compressor = build_compressor(cfg)
            compressor.inner_compressor.model.set_attn_implementation('eager')
            compressors.append(compressor)
        return compressors[0]

    PreCompressorFactory.from_config = staticmethod(compressor_once)
    build_embedding = huggingface.SentenceTransformer
    encoders = []

    def encoder_once(*args, **kwargs):
        if not encoders:
            encoders.append(build_embedding(*args, **kwargs))
        return encoders[0]

    huggingface.SentenceTransformer = encoder_once

    def generate_extract(prompts):
        ready = {}
        for system, group in groupby(sorted(prompts), key=lambda item: item[0]):
            messages = [user for _, user in group]
            sizes = [writer_input_size(reader.tokenizer, system, message) for message in messages]
            if max(sizes) > 8192:
                raise ValueError('A LightMem extraction request exceeds 8,192 tokens')
            for start in range(0, len(messages), batch_size):
                texts = messages[start:start+batch_size]
                replies = reader.generate_many(system, texts, write_limit, batch_size)
                for message, n, reply in zip(texts, sizes[start:start+batch_size], replies, strict=True):
                    m = len(reader.tokenizer(reply, add_special_tokens=False).input_ids)
                    reply, recovered, count = checked_facts(reply, recover_truncated)
                    ready[system, message] = (reply, dict(prompt_tokens=n, completion_tokens=m, total_tokens=n+m))
                    calls.update(requests=1, input_tokens=n, output_tokens=m, recovered_lists=int(recovered),
                                 empty_lists=int(count == 0), complete_fact_entries=count)
        return ready

    return upstream_memory, calls, generate_extract


def add_session(memory, messages):
    """Keep completed segments when the author API also flushes the last segment."""
    buffer = memory.senmem_buffer_manager
    add, cut = buffer.add_messages, buffer.cut_with_segmenter
    completed = []

    def keep_completed(*args, **kwargs):
        segments = add(*args, **kwargs)
        completed.extend(segments)
        return segments

    def cut_with_tail(segmenter, text_embedder, force_segment=False):
        pending = cut(segmenter, text_embedder, force_segment=force_segment)
        return completed + pending if force_segment else pending

    buffer.add_messages = keep_completed
    buffer.cut_with_segmenter = cut_with_tail
    try:
        memory.add_memory(messages=messages, force_segment=True, force_extract=True)
    finally:
        buffer.add_messages, buffer.cut_with_segmenter = add, cut


def capture_session(upstream, memory, messages):
    extract = memory.manager.meta_text_extract
    convert = upstream.convert_extraction_results_to_memory_entries
    statistics = dict(memory.token_stats)
    planned = {}

    def record_extract(**kwargs):
        planned['extract'] = kwargs
        return extract(**kwargs)

    def record_convert(**kwargs):
        planned['convert'] = kwargs
        return []

    memory.manager.collect = set()
    memory.manager.meta_text_extract = record_extract
    upstream.convert_extraction_results_to_memory_entries = record_convert
    try:
        add_session(memory, messages)
        if 'extract' not in planned or 'convert' not in planned or not memory.manager.collect:
            raise ValueError('LightMem did not schedule extraction for a visible session')
        planned['prompts'] = memory.manager.collect
    finally:
        memory.manager.collect = None
        memory.manager.meta_text_extract = extract
        memory.token_stats = statistics
        upstream.convert_extraction_results_to_memory_entries = convert
    return planned


def evidence(memory, case, visible_dates):
    """Record the official retrieval results with their original stored ID and date."""
    original = memory.embedding_retriever.search
    found = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        found.extend(result)
        return result

    memory.embedding_retriever.search = observe
    try:
        memory.retrieve(case['question'], limit=RETRIEVE_K)
    finally:
        memory.embedding_retriever.search = original
    rows = []
    for r in found:
        payload = r['payload']
        stamp = payload['time_stamp']
        day = stamp[:10].replace('/', '-')
        seq = visible_dates[day]
        if seq > case['boundary']:
            raise ValueError('LightMem returned future memory')
        name = str(r['id'])
        text = render_turn(dict(turn_id=name, seq=seq, topic=stamp, content=payload['memory']))
        rows.append(dict(seq=seq, sources=[name], text=text))
    return rows


def run(args):
    if args.write_limit <= 0:
        raise ValueError('The writer output limit must be positive')
    commit = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != REVISION:
        raise ValueError('LightMem upstream changed')
    cases, histories = load_sample(args.protocol, args.data)
    config = conf(args)
    plan = dict(cohort_sha256=COHORT_SHA, data_sha256=DATA_SHA, upstream_revision=commit,
                code_sha256=file_hash(Path(__file__)), common_sha256=file_hash(Path('scripts/live_nonchange_baseline.py')),
                compressor_sha256=file_hash(args.compressor / 'model.safetensors'),
                embedding_sha256=file_hash(args.embedding / 'model.safetensors'),
                config=config, retrieve_k=RETRIEVE_K, sleep_threshold=SLEEP_THRESHOLD, writer_batch=WRITE_BATCH,
                recover_truncated=args.recover_truncated,
                raw_turns={str(i): len(stream) for i, stream in histories.items()}, **reader_pins(args.model_dir))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'protocol.json'
    if path.is_file() and read_json(path) != plan:
        raise ValueError('The registered LightMem baseline changed')
    write_json(path, plan)
    reader = get_reader(args)
    upstream, calls, generate_extract = setup(args.upstream, reader, 1 if args.pilot else WRITE_BATCH,
                                             args.write_limit, args.recover_truncated)
    grouped = defaultdict(list)
    for case in cases:
        grouped[case['persona'], case['boundary']].append(case)
    start, rows, store_stats = perf_counter(), [], {}
    memories, staged = {}, {}
    for persona, notes in histories.items():
        memory = upstream.LightMemory.from_config(config)
        memories[persona] = memory
        staged[persona] = []
        for _, group in groupby(enumerate(notes, 1), lambda item: item[1]['session']):
            session = list(group)
            boundary, latest = session[-1]
            messages = [dict(role=role, content=text, time_stamp=str(n['date'])) for _, n in session
                        for role, text in [('user', n['text']), ('assistant', '')]]
            pending = capture_session(upstream, memory, messages)
            staged[persona].append((boundary, latest, pending))
            count = len(staged[persona])
            if count == 1 or count % 10 == 0:
                print('LIGHTMEM_SEGMENTED', persona, count, boundary, flush=True)
            if args.pilot and count == args.pilot:
                break
        if args.pilot:
            break
    ready = {}
    for persona, memory in memories.items():
        locations = {}
        sessions = 0
        for boundary, latest, pending in staged[persona]:
            ready.update(generate_extract(pending['prompts'] - ready.keys()))
            locations[str(latest['date'])[:10].replace('/', '-')] = boundary
            memory.manager.ready = ready
            try:
                replies = memory.manager.meta_text_extract(**pending['extract'])
            finally:
                memory.manager.ready = {}
            conversion = {k: v for k, v in pending['convert'].items() if k != 'extracted_results'}
            for reply in replies:
                if reply is not None:
                    memory.token_stats['add_memory_calls'] += 1
                    for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                        memory.token_stats['add_memory_'+field] += reply['usage'][field]
            indexed = write_verified_session(memory, upstream, replies, conversion)
            calls.update(indexed_entries=indexed, sessions_read_back=int(indexed > 0))
            sessions += 1
            queries = grouped[persona, boundary]
            if queries or args.pilot and sessions == args.pilot:
                memory.construct_update_queue_all_entries()
                memory.offline_update_all_entries(score_threshold=SLEEP_THRESHOLD, max_workers=2)
                for case in queries:
                    selected = evidence(memory, case, locations)
                    rows.extend(pack(case, selected, reader.tokenizer, 'lightmem'))
            if sessions == 1 or sessions % 5 == 0 or queries:
                print('LIGHTMEM_PROGRESS', persona, sessions, boundary, 'LLM calls', calls['requests'],
                      'packed', len(rows), flush=True)
            if args.pilot and sessions == args.pilot:
                case = dict(next(c for c in cases if c['persona'] == persona), boundary=boundary)
                sample = evidence(memory, case, locations)
                if not sample:
                    raise ValueError('The LightMem pilot retrieved no stored text')
                print('LIGHTMEM_PILOT', len(sample), 'retrieved entries', dict(calls), memory.token_stats, flush=True)
                return
        store_stats[str(persona)] = dict(memory.token_stats)
        write_json(args.output / 'partial.json', dict(rows=rows, writer_cost=calls, per_person=store_stats))
    summary = score(rows, reader)
    write_json(args.output / 'results.json', dict(protocol=plan, rows=rows, summary=summary,
                                               writer_cost=calls, store_stats=store_stats, seconds=perf_counter()-start))
    print('LIGHTMEM_DONE', summary, dict(calls), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('protocol', 'data', 'upstream', 'model-dir', 'embedding', 'compressor', 'output'):
        p.add_argument('--'+field, type=Path, required=True)
    p.add_argument('--pilot', type=int, default=0)
    p.add_argument('--write-limit', type=int, default=WRITE_LIMIT)
    p.add_argument('--recover-truncated', action='store_true',
                   help='Allow partial fact lists for diagnostic runs and count recovered replies')
    run(p.parse_args())

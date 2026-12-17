"""Run A-MEM's official robust writer on the frozen five-neighbor pilot inputs."""
import argparse
from ast import literal_eval
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace

from associative_memory.cli import read_json, write_json
from scripts.live_amem_nonchange_trial import REVISION, upstream_modules
from scripts.live_amem_writer_swap import REFERENCE_SHA, REPO, REVISION as MODEL_REVISION
from scripts.live_memory_trial import file_hash


UPSTREAM = {
    'memory_layer_robust.py': '5214a4fb3094dd081b85176bebe6ef2362325fc3474c3f804850a682aff88197',
    'llm_text_parsers.py': 'c4106de7dfddf36ea1e397c2146579e223fc05d1758d3845582c7af73f5827a6',
}
INPUT_SHA = '0b202904d8d4292cf38b5bede7828ace01e0061ceb7201fb1a77da22d3546f2c'
INDENT = '\n' + ' ' * 32
STAGES = {
    'decision': ('You are an AI memory evolution agent.', 256),
    'connect': ('Given the new memory and its neighbors', 384),
    'update': ('Given the new memory and its neighbor memories', 2048),
}


def load_upstream(source):
    for name, digest in UPSTREAM.items():
        if file_hash(source / name) != digest:
            raise ValueError(f'Unexpected author source: {name}')
    memory, _ = upstream_modules(source)
    sys.modules['memory_layer'] = memory
    sys.path.insert(0, str(source.resolve()))
    try:
        return import_module('memory_layer_robust')
    finally:
        sys.path.pop(0)


def unpack_fixture(prompt):
    new = prompt.split(INDENT + 'The new memory context:', 1)[1]
    metadata, neighbors = new.split(INDENT + 'The nearest neighbors memories:', 1)
    context, rest = metadata.split(INDENT + 'content: ', 1)
    content, keywords = rest.rsplit(INDENT + 'keywords: ', 1)
    neighborhood = neighbors.split(INDENT + 'Based on this information, determine:', 1)[0].strip() + '\n'
    blocks = re.split(r'(?m)^memory index:(\d+)\t talk start time:', neighborhood)
    if blocks[0] or len(blocks) != 11:
        raise ValueError('Expected exactly five labeled neighbors')
    entries = {}
    for index, record in zip(blocks[1::2], blocks[2::2], strict=True):
        timestamp, tail = record.rstrip('\n').split('\t memory content: ', 1)
        raw_content, tail = tail.split('\t memory context: ', 1)
        raw_context, tail = tail.split('\t memory keywords: ', 1)
        raw_keywords, raw_tags = tail.split('\t memory tags: ', 1)
        entries[int(index)] = dict(timestamp=timestamp, content=raw_content, context=raw_context,
                                   keywords=literal_eval(raw_keywords), tags=literal_eval(raw_tags))
    if len(entries) != 5:
        raise ValueError('Expected five distinct neighbors')
    return dict(content=content, context=context.strip(), keywords=literal_eval(keywords)), entries, neighborhood


class FrozenRetriever:
    def __init__(self, indices):
        self.indices = list(indices)
        self.added_documents = []

    def search(self, query, k):
        return self.indices[:k]

    def add_documents(self, documents):
        self.added_documents.extend(documents)


def build_memory(module, fixture, transport):
    note, entries, expected = fixture
    memory = module.RobustAgenticMemorySystem.__new__(module.RobustAgenticMemorySystem)
    memory.memories = {
        str(index): module.RobustMemoryNote(id=str(index), **entries.get(index, {'content': ''}))
        for index in range(max(entries) + 1)
    }
    memory.retriever = FrozenRetriever(entries)
    memory.llm_controller = SimpleNamespace(llm=transport)
    memory.refresh_index = False
    memory.evo_cnt, memory.evo_threshold = 0, 100
    actual, indices = memory.find_related_memories(note['content'], k=5)
    if actual != expected or indices != list(entries):
        raise ValueError('The author writer did not receive the exact frozen neighbor text')
    return memory


class LocalPlainTextTransport:
    def __init__(self, model, tokenizer, torch, system_message, receipt_root, force_update):
        self.model = model
        self.tokenizer = tokenizer
        self.torch = torch
        self.system_message = system_message
        self.receipt_root = receipt_root
        self.receipts = []
        self.force_update = force_update

    def get_completion(self, prompt, temperature=0.7):
        stage, limit = next((name, cap) for name, (prefix, cap) in STAGES.items() if prompt.startswith(prefix))
        if stage == 'decision' and self.force_update:
            return 'DECISION: UPDATE_NEIGHBOR\nREASON: Isolate the upstream neighbor update step.'
        target = self.receipt_root / f'{self.sample}-{stage}.json'
        messages = [dict(role='system', content=self.system_message), dict(role='user', content=prompt)]
        batch = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors='pt',
        ).to(next(self.model.parameters()).device)
        size = batch['input_ids'].shape[1]
        print(f'AMEM_ROBUST_GENERATING sample={self.sample} stage={stage} input={size} cap={limit}', flush=True)
        start = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **batch, do_sample=False, max_new_tokens=limit,
                pad_token_id=self.tokenizer.pad_token_id,
            )[0, size:].tolist()
        reply = self.tokenizer.decode(output, skip_special_tokens=True).strip()
        seconds = perf_counter() - start
        eos = self.model.generation_config.eos_token_id
        reached_limit = len(output) == limit and output[-1] not in eos
        receipt = dict(stage=stage, prompt=prompt, reply=reply, input_tokens=size,
                       generated_tokens=len(output), reached_limit=reached_limit, seconds=seconds)
        write_json(target.with_suffix('.tmp'), receipt)
        target.with_suffix('.tmp').replace(target)
        self.receipts.append(dict(receipt, path=str(target)))
        print(f'AMEM_ROBUST_REPLY sample={self.sample} stage={stage} tokens={len(output)} seconds={seconds:.2f}', flush=True)
        return reply


def main(args):
    if file_hash(args.inputs) != INPUT_SHA:
        raise ValueError('The frozen pilot input changed')
    inputs = read_json(args.inputs)
    if inputs['reference_sha256'] != REFERENCE_SHA:
        raise ValueError('Expected the frozen 4B pilot inputs')
    module = load_upstream(args.upstream)
    fixtures = {}
    for sample in args.samples:
        request = inputs['requests'][sample - 1]
        if sha256(request['prompt'].encode()).hexdigest() != request['prompt_sha256']:
            raise ValueError('Frozen prompt checksum failed')
        fixtures[sample] = unpack_fixture(request['prompt'])
        build_memory(module, fixtures[sample], None)
    print('AMEM_ROBUST_FIXTURES_VERIFIED', list(fixtures), flush=True)
    if args.prepare_only:
        return

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

    pinned = read_json(args.checkpoint_protocol)
    if pinned['model_revision'] != MODEL_REVISION or pinned['reference_results_sha256'] != REFERENCE_SHA:
        raise ValueError('Unexpected verified checkpoint protocol')
    for name in pinned['checkpoint_hashes']:
        path = args.model_dir / name
        if not path.is_file() or path.stat().st_mtime_ns > args.checkpoint_protocol.stat().st_mtime_ns:
            raise ValueError(f'Checkpoint file changed after verification: {name}')
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_root = args.output / 'receipts'
    receipt_root.mkdir(exist_ok=True)
    target = args.output / 'results.json'
    if target.exists():
        raise FileExistsError(target)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    tokenizer_source = args.tokenizer_dir / 'tokenizer.json'
    if file_hash(tokenizer_source) != pinned['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from the frozen pilot')
    generation = GenerationConfig.from_dict(pinned['reference_generation_config'])
    generation.eos_token_id = pinned['generation_eos_token_ids']
    generation.do_sample = False
    protocol = dict(
        model=REPO, model_revision=MODEL_REVISION, weights=pinned['weights'], precision='BF16',
        inputs_sha256=INPUT_SHA, checkpoint_protocol_sha256=file_hash(args.checkpoint_protocol),
        upstream_revision=REVISION, upstream_hashes=UPSTREAM, code_sha256=file_hash(Path(__file__)),
        samples=args.samples, stages={k: v[1] for k, v in STAGES.items()}, thinking=False, do_sample=False,
        eos_token_ids=generation.eos_token_id, construction='Original add_note with frozen metadata and neighbors',
        force_update_diagnostic=args.force_update,
    )
    write_json(args.output / 'protocol.json', protocol)
    print('AMEM_ROBUST_LOADING', flush=True)
    start = perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, device_map={'': 0}, dtype=torch.bfloat16,
        attn_implementation='eager', local_files_only=True,
    ).eval()
    model.generation_config = generation
    load_seconds = perf_counter() - start
    writer = LocalPlainTextTransport(
        model, tokenizer, torch, module.RobustBaseLLMController.SYSTEM_MESSAGE, receipt_root, args.force_update,
    )
    results = []
    for sample, fixture in fixtures.items():
        writer.sample, writer.receipts = sample, []
        module.FAILURES.clear()
        memory = build_memory(module, fixture, writer)
        note, neighbors, _ = fixture
        new_id = memory.add_note(**note, id='new-note', category='Uncategorized', tags=[])
        saved = memory.memories[new_id]
        edited = []
        for idx, before in neighbors.items():
            actual = memory.memories[str(idx)]
            edited.append(dict(index=idx, context_changed=before['context'] != actual.context,
                               tags_changed=before['tags'] != actual.tags,
                               context=actual.context, tags=actual.tags))
        recorded = {row['stage']: row for row in writer.receipts}
        decision = (dict(decision='UPDATE_NEIGHBOR', source='diagnostic override') if args.force_update
                    else module.parse_evolution_decision(recorded['decision']['reply']))
        updates = [dict(row) for row in module.parse_update_neighbors(recorded['update']['reply'], 5)] if 'update' in recorded else []
        result = dict(
            sample=sample, prompt_sha256=inputs['requests'][sample - 1]['prompt_sha256'],
            note_stored=new_id == 'new-note', indexed_documents=len(memory.retriever.added_documents),
            evolved=bool(memory.evo_cnt), decision=decision, links=saved.links, tags=saved.tags,
            neighbor_entries_with_context=sum(bool(upd['context']) for upd in updates),
            neighbor_entries_with_tags=sum(bool(upd['tags']) for upd in updates),
            neighbors=edited, calls=writer.receipts, failures=dict(module.FAILURES),
        )
        results.append(result)
        state = dict(protocol=protocol, model_load_seconds=load_seconds, rows=results,
                     completed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'))
        write_json(target.with_suffix('.tmp'), state)
        target.with_suffix('.tmp').replace(target if len(results) == len(fixtures) else args.output / 'partial.json')
        print(f'AMEM_ROBUST_SAMPLE_DONE {sample}', flush=True)
    print('AMEM_ROBUST_DONE', len(results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'upstream', 'checkpoint-protocol', 'model-dir', 'tokenizer-dir', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--samples', type=int, nargs='+', choices=range(1, 9), default=[2, 1])
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--force-update', action='store_true',
                        help='Exercise the real neighbor update step with the decision fixed to UPDATE_NEIGHBOR')
    main(parser.parse_args())

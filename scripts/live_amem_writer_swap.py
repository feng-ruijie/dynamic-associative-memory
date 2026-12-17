"""Repeat the eight saved A-MEM evolution requests with Qwen3.8-27B."""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from associative_memory.cli import read_json, write_json
from scripts.live_amem_evolution_pilot import OUTPUT_LIMIT, SAMPLE_SIZE
from scripts.live_amem_nonchange_trial import SYSTEM, StructuredReader
from scripts.live_memory_trial import file_hash
from scripts.live_nonchange_baseline import reader_pins


REPO = 'Qwen/Qwen3.8-27B'
REVISION = '37561816e66b5b9153b1b64c10968c18c1e6f4a0'
REFERENCE_SHA = 'ec0454422a034bc4ce5454a9630ee6dadbf8494d3859f0ccfbc1f474901ecd40'


def load_requests(reference, protocol):
    rows = reference['rows']
    requests = protocol['requests']
    if len(rows) != SAMPLE_SIZE or len(requests) != SAMPLE_SIZE:
        raise ValueError('Expected eight frozen A-MEM evolution requests')
    prompts = []
    for slot, (request, row) in enumerate(zip(requests, rows, strict=True)):
        if request['batch_position'] != slot or any(row[k] != v for k, v in request.items()):
            raise ValueError('Saved A-MEM request ordering differs')
        path = Path(request['receipt'])
        if file_hash(path) != request['receipt_sha256']:
            raise ValueError(f'Saved A-MEM receipt changed: {path}')
        source = read_json(path)['request']
        prompt = source['messages'][slot]
        if (source['schema'] != protocol['schema'] or source['system'] != SYSTEM
                or source['stage'] != 'evolution' or len(source['messages']) != SAMPLE_SIZE
                or sha256(prompt.encode()).hexdigest() != request['prompt_sha256']):
            raise ValueError(f'Saved A-MEM request changed: {path}')
        prompts.append(prompt)
    return prompts


def verify_weights(model_dir, manifest_path):
    manifest = read_json(manifest_path)
    if manifest['id'] != REPO or manifest['sha'] != REVISION:
        raise ValueError('Unexpected checkpoint revision')
    index_path = model_dir / 'model.safetensors.index.json'
    index = read_json(index_path)
    expected = {item['rfilename']: item['lfs']['sha256'] for item in manifest['siblings']
                if item['rfilename'].endswith('.safetensors')}
    if set(expected) != set(index['weight_map'].values()):
        raise ValueError('Checkpoint index differs from the official shard list')
    checkpoint_files = ['config.json', 'generation_config.json', index_path.name,
                        'tokenizer.json', 'tokenizer_config.json']
    hashes = {name: file_hash(model_dir / name) for name in checkpoint_files}
    for name, digest in sorted(expected.items()):
        if file_hash(model_dir / name) != digest:
            raise ValueError(f'Checkpoint shard checksum failed: {name}')
        hashes[name] = digest
        print(f'AMEM_WRITER_SHARD_VERIFIED {name}', flush=True)
    return hashes


def reply_metrics(text, schema):
    accepted = StructuredReader.complete_json(text, schema)
    if accepted is None:
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            return dict(schema_valid=False, five_neighborhood_entries=False,
                        json_error=error.msg, json_error_position=error.pos)
        return dict(schema_valid=False, five_neighborhood_entries=False, json_error='Schema mismatch')
    obj = json.loads(accepted)
    contexts = len(obj['new_context_neighborhood'])
    tags = len(obj['new_tags_neighborhood'])
    return dict(schema_valid=True, five_neighborhood_entries=contexts == tags == 5,
                neighbor_contexts=contexts, neighbor_tag_lists=tags,
                should_evolve=obj['should_evolve'], actions=obj['actions'])


def run(args):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

    if file_hash(args.reference) != REFERENCE_SHA:
        raise ValueError('The frozen 4B pilot changed')
    reference = read_json(args.reference)
    old = reference['protocol']
    if (old['batch_size'] != SAMPLE_SIZE or old['max_output'] != OUTPUT_LIMIT
            or old['do_sample'] or old['thinking'] or old['first_pass'] != 'structured'):
        raise ValueError('Unexpected generation settings in the frozen pilot')
    pins = reader_pins(args.reference_model_dir)
    for field in ('model_revision', 'weights', 'tokenizer_sha256', 'template_sha256'):
        if old[field] != pins[field]:
            raise ValueError(f'The original model pins differ in {field}')
    if file_hash(Path('scripts/live_amem_nonchange_trial.py')) != old['writer_adapter_sha256']:
        raise ValueError('The structured writer adapter differs from the frozen pilot')
    prompts = load_requests(reference, old)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / 'results.json'
    if target.exists():
        raise FileExistsError(f'An existing pilot result is already recorded: {target}')

    tokenizer = AutoTokenizer.from_pretrained(args.reference_model_dir, local_files_only=True)
    candidate = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if (tokenizer.get_vocab() != candidate.get_vocab()
            or tokenizer.eos_token_id != candidate.eos_token_id
            or tokenizer.pad_token_id != candidate.pad_token_id):
        raise ValueError('The checkpoints do not share the same vocabulary and special token IDs')
    tokenizer.padding_side = 'left'
    messages = [tokenizer.apply_chat_template(
        [dict(role='system', content=SYSTEM), dict(role='user', content=prompt)],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) for prompt in prompts]
    encoded = tokenizer(messages, padding=True, add_special_tokens=False, return_tensors='pt')
    sizes = encoded['attention_mask'].sum(dim=1).tolist()
    if sizes != [row['input_tokens'] for row in reference['rows']]:
        raise ValueError('The encoded prompt lengths differ from the frozen 4B pilot')
    print(f'AMEM_WRITER_INPUTS_VERIFIED {len(prompts)} requests, {sum(sizes)} tokens', flush=True)

    hashes = verify_weights(args.model_dir, args.manifest)
    reference_config = AutoConfig.from_pretrained(args.reference_model_dir, local_files_only=True)
    reference_config_path = args.reference_model_dir / 'generation_config.json'
    if reference_config_path.is_file():
        generation = GenerationConfig.from_pretrained(args.reference_model_dir, local_files_only=True)
    else:
        generation = GenerationConfig.from_model_config(reference_config)
        reference_config_path = args.reference_model_dir / 'config.json'
    reference_generation = generation.to_diff_dict()
    eos_ids = generation.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    # JSON completion emits the tokenizer EOS. Register it as a stopping token
    # so a completed reply does not keep emitting invisible EOS tokens.
    generation.eos_token_id = list(dict.fromkeys([*(eos_ids or []), tokenizer.eos_token_id]))
    protocol = dict(
        old, model=REPO, model_revision=REVISION,
        weights={name: digest for name, digest in hashes.items() if name.endswith('.safetensors')},
        checkpoint_hashes=hashes, official_manifest_sha256=file_hash(args.manifest),
        precision='BF16', attention='eager', reference_results_sha256=REFERENCE_SHA,
        code_sha256=file_hash(Path(__file__)), batch_size=args.batch_size,
        tokenizer_source='Frozen Qwen3.5-4B tokenizer and prompt template',
        reference_generation_config_sha256=file_hash(reference_config_path),
        reference_generation_config=reference_generation,
        generation_eos_token_ids=generation.eos_token_id,
    )
    write_json(args.output / f'protocol-batch{args.batch_size}.json', protocol)
    print('AMEM_WRITER_LOADING', flush=True)
    start = perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, local_files_only=True, device_map={'': 0},
        dtype=torch.bfloat16, attn_implementation='eager',
    ).eval()
    # Retain the previous generation settings, including EOS handling.
    model.generation_config = generation
    device = next(model.parameters()).device
    if device.type != 'cuda':
        raise ValueError('Expected generation on the accelerator')
    load_seconds = perf_counter() - start
    reader = SimpleNamespace(torch=torch, tokenizer=tokenizer, model=model, device=device)
    structured = StructuredReader(reader, args.output / 'structured_receipts')
    rows, generation_seconds = [], 0.0
    for left in range(0, SAMPLE_SIZE, args.batch_size):
        right = min(left + args.batch_size, SAMPLE_SIZE)
        batch = {name: value[left:right].to(device) for name, value in encoded.items()}
        print(f'AMEM_WRITER_GENERATING {left + 1}-{right} of {SAMPLE_SIZE}', flush=True)
        start = perf_counter()
        replies = structured.generate_constrained(batch, old['schema'], OUTPUT_LIMIT)
        torch.cuda.synchronize()
        generation_seconds += perf_counter() - start
        lengths = [len(ids) for ids in tokenizer(replies, add_special_tokens=False).input_ids]
        for slot, reply, length in zip(range(left, right), replies, lengths, strict=True):
            previous = reference['rows'][slot]
            rows.append(dict(
                old['requests'][slot], input_tokens=sizes[slot], output_text_tokens=length,
                reply=reply, **reply_metrics(reply, old['schema']),
                reference=dict(output_text_tokens=previous['output_text_tokens'],
                               **reply_metrics(previous['reply'], old['schema'])),
            ))
        if right < SAMPLE_SIZE:
            partial = args.output / f'partial-batch{args.batch_size}.json'
            write_json(partial.with_suffix('.tmp'), dict(
                protocol=protocol, rows=rows, generation_seconds=generation_seconds,
            ))
            partial.with_suffix('.tmp').replace(partial)
        print(f'AMEM_WRITER_BATCH_DONE {left + 1}-{right} of {SAMPLE_SIZE}', flush=True)
    summary = dict(
        replies=len(rows), schema_valid=sum(row['schema_valid'] for row in rows),
        five_neighborhood_entries=sum(row['five_neighborhood_entries'] for row in rows),
        input_tokens=sum(sizes), output_text_tokens=sum(row['output_text_tokens'] for row in rows),
        seconds=generation_seconds, model_load_seconds=load_seconds,
        peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(),
        completed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
    )
    write_json(target.with_suffix('.tmp'), dict(protocol=protocol, summary=summary, rows=rows))
    target.with_suffix('.tmp').replace(target)
    print('AMEM_WRITER_DONE', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'reference-model-dir', 'model-dir', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--batch-size', type=int, choices=(1, 2, 4, 8), default=SAMPLE_SIZE)
    run(parser.parse_args())

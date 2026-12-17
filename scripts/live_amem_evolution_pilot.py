"""Retry saved five-neighbor evolution prompts with a single structured generation."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from associative_memory.cli import read_json, write_json
from scripts.live_amem_nonchange_trial import SYSTEM, StructuredReader
from scripts.live_automatic_links_trial import get_reader
from scripts.live_memory_trial import file_hash
from scripts.live_nonchange_baseline import reader_pins


SAMPLE_SIZE = 8
OUTPUT_LIMIT = 2048


def select_failures(previous):
    candidates = [[] for _ in range(SAMPLE_SIZE)]
    schema = None
    receipts = previous / 'structured_receipts'
    for path in sorted(receipts.glob('*.json'), key=lambda p: (p.stat().st_mtime_ns, p.name)):
        row = read_json(path)
        request = row['request']
        if request['stage'] != 'evolution' or len(request['messages']) != SAMPLE_SIZE:
            continue
        if request['system'] != SYSTEM or request['max_output'] != 384:
            raise ValueError('Unexpected source evolution configuration')
        if schema is None:
            schema = request['schema']
        elif schema != request['schema']:
            raise ValueError('Source evolution requests use different schemas')
        for slot, (prompt, answer) in enumerate(zip(request['messages'], row['answers'], strict=True)):
            if 'The number of neighbors is 5.' not in prompt:
                continue
            if StructuredReader.complete_json(answer, schema) is not None:
                continue
            candidates[slot].append((path, prompt))

    if any(not group for group in candidates):
        raise ValueError('Expected a failed five-neighbor reply in each saved batch position')
    # Spread the sample over early and late rounds, using each batch position once.
    selected = [group[slot * (len(group) - 1) // (SAMPLE_SIZE - 1)] for slot, group in enumerate(candidates)]
    if len({prompt for _, prompt in selected}) != SAMPLE_SIZE:
        raise ValueError('The pilot must contain distinct saved prompts')
    return schema, selected


def run(args):
    previous_protocol = args.previous / 'protocol.json'
    previous = read_json(previous_protocol)
    pins = reader_pins(args.model_dir)
    for field in ('model_revision', 'weights', 'tokenizer_sha256', 'template_sha256'):
        if pins[field] != previous[field]:
            raise ValueError(f'The pilot reader differs in {field}')
    writer_path = Path('scripts/live_amem_nonchange_trial.py')
    if file_hash(writer_path) != previous['code_sha256']:
        raise ValueError('The structured generation adapter differs from the source run')
    schema, selected = select_failures(args.previous)
    requests = [dict(receipt=str(path), receipt_sha256=file_hash(path), batch_position=slot,
                     prompt_sha256=sha256(prompt.encode()).hexdigest())
                for slot, (path, prompt) in enumerate(selected)]
    protocol = dict(
        previous_protocol_sha256=file_hash(previous_protocol), model_revision=pins['model_revision'],
        weights=pins['weights'], tokenizer_sha256=pins['tokenizer_sha256'],
        template_sha256=pins['template_sha256'], writer_adapter_sha256=previous['code_sha256'],
        code_sha256=file_hash(Path(__file__)), first_pass='structured', do_sample=False,
        thinking=False, max_output=OUTPUT_LIMIT, batch_size=SAMPLE_SIZE,
        sample='Previously failed five-neighbor updates, spread across rounds and batch positions.',
        schema=schema, requests=requests,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    pin_path = args.output / 'protocol.json'
    if pin_path.is_file() and read_json(pin_path) != protocol:
        raise ValueError('The registered pilot changed')
    write_json(pin_path, protocol)
    print(f'AMEM_EVOLUTION_PILOT_REGISTERED {len(requests)} saved prompts', flush=True)
    if args.register_only:
        return

    target = args.output / 'results.json'
    if target.is_file():
        saved = read_json(target)
        if saved['protocol'] != protocol or len(saved['rows']) != SAMPLE_SIZE:
            raise ValueError('A different pilot result already exists')
        print('AMEM_EVOLUTION_PILOT_CACHED', saved['summary'], flush=True)
        return

    start = perf_counter()
    reader = get_reader(args)
    structured = StructuredReader(reader, args.output / 'structured_receipts')
    load_seconds = perf_counter() - start
    messages = [reader.tokenizer.apply_chat_template(
        [dict(role='system', content=SYSTEM), dict(role='user', content=prompt)],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) for _, prompt in selected]
    batch = reader.tokenizer(messages, padding=True, add_special_tokens=False, return_tensors='pt').to(reader.device)
    sizes = batch['attention_mask'].sum(dim=1).tolist()
    if max(sizes) > 8192:
        raise ValueError('A pilot request exceeds 8,192 input tokens')
    print(f'AMEM_EVOLUTION_PILOT_GENERATING {len(messages)} requests, maximum input {max(sizes)} tokens', flush=True)
    start = perf_counter()
    replies = structured.generate_constrained(batch, schema, OUTPUT_LIMIT)
    reader.torch.cuda.synchronize()
    seconds = perf_counter() - start
    lengths = [len(ids) for ids in reader.tokenizer(replies, add_special_tokens=False).input_ids]
    rows = [dict(request, input_tokens=n, output_text_tokens=m, reply=reply,
                 schema_valid=StructuredReader.complete_json(reply, schema) is not None)
            for request, n, m, reply in zip(requests, sizes, lengths, replies, strict=True)]
    summary = dict(replies=len(rows), schema_valid=sum(row['schema_valid'] for row in rows),
                   input_tokens=sum(sizes), output_text_tokens=sum(lengths),
                   seconds=seconds, model_load_seconds=load_seconds)
    write_json(target.with_suffix('.tmp'), dict(protocol=protocol, summary=summary, rows=rows))
    target.with_suffix('.tmp').replace(target)
    print('AMEM_EVOLUTION_PILOT_DONE', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('previous', 'model-dir', 'output'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--register-only', action='store_true')
    run(parser.parse_args())

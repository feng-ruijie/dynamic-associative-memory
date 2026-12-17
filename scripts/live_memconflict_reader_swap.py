"""Replay the historical reader diagnostic. Use scripts.memconflict_official for benchmark runs."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import render_turn
from scripts.live_amem_writer_swap import REPO, REVISION
from scripts.live_memconflict_predecessor_trial import get_encoder, pack, user_notes, word_metrics
from scripts.live_memory_trial import file_hash
from scripts.live_nonchange_baseline import COHORT_SHA, load_sample, reader_pins


REFERENCE_SHA = 'ad9f1002b8452a6cd92d7c34b39d94cb1cf40a977132eaf95b6f9459559c2089'
ARM = ('predecessor', 'backward', 600)


def case_key(row):
    return row['persona'], row['session'], row['id']


def selected(row):
    return (row['retrieval'], row['reader'], row['cap']) == ARM


def metrics(rows):
    return dict(
        questions=len(rows), word_f1=100 * mean(row['f1'] for row in rows),
        exact_matches=sum(row['exact'] for row in rows),
        unknown=sum(row['answer'].strip().strip('.').casefold() == 'unknown' for row in rows),
        input_tokens=sum(row['input_tokens'] for row in rows),
        output_text_tokens=sum(row['output_tokens'] for row in rows),
    )


def restore_rows(cases, reference_rows, receipts, system):
    messages = {}
    for path in sorted(receipts.glob('*.json')):
        request = read_json(path)['request']
        if request['prompt'] == system:
            for message in request.get('questions') or [request['question']]:
                messages[sha256(message.encode()).hexdigest()] = message
    return [dict(reference_rows[case_key(case)],
                 message=messages[reference_rows[case_key(case)]['request_sha256']])
            for case in cases]


def rebuild_rows(args, cases, histories, original, reference_rows, tokenizer):
    # Preserve the earlier run's indexed horizons and each question's causal cutoff.
    horizons = defaultdict(int)
    for case in original['cases']:
        horizons[case['persona']] = max(horizons[case['persona']], case['boundary'])
    with args.data.open(encoding='utf-8') as source:
        for persona, line in enumerate(source):
            if persona in histories and len(histories[persona]) != horizons[persona]:
                histories[persona] = list(user_notes(json.loads(line)))[:horizons[persona]]
    start = perf_counter()
    encoder = get_encoder(args.encoder)
    encoder_load = perf_counter() - start
    index_seconds, retrieval_seconds, rows = 0.0, 0.0, []
    for persona, notes in histories.items():
        start = perf_counter()
        records = [render_turn(dict(turn_id=note['id'], seq=i, topic='', content=note['text']))
                   for i, note in enumerate(notes, 1)]
        vectors = encoder.encode_many(['\n' + note['text'] for note in notes])
        index_seconds += perf_counter() - start
        start = perf_counter()
        for case in cases:
            if case['persona'] != persona:
                continue
            row = next(row for row in pack(case, notes, records, vectors, encoder, tokenizer) if selected(row))
            old = reference_rows[case_key(case)]
            digest = sha256(row['message'].encode()).hexdigest()
            if (digest != old['request_sha256'] or row['sources'] != old['sources']
                    or row['input_tokens'] != old['input_tokens']):
                raise ValueError(f'Retrieval differs from the 4B reference for {case_key(case)}')
            rows.append(dict(row, request_sha256=digest))
        retrieval_seconds += perf_counter() - start
        print(f'OUR_27B_RETRIEVED persona={persona} indexed={len(notes)} matched={len(rows)}/32', flush=True)
    return rows, dict(encoder_load_seconds=encoder_load, index_seconds=index_seconds,
                      indexed_messages=sum(len(notes) for notes in histories.values()),
                      retrieval_seconds=retrieval_seconds)


def run(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    start = perf_counter()
    local_zone = timezone(timedelta(hours=8))
    started_at = datetime.now(local_zone).isoformat(timespec='seconds')
    if file_hash(args.reference) != REFERENCE_SHA:
        raise ValueError('The reference 4B result changed')
    reference = read_json(args.reference)
    original = read_json(args.cohort)
    if reference['protocol'] != original:
        raise ValueError('The reference protocol changed')
    if args.encoder and file_hash(args.encoder) != original['encoder_code_sha256']:
        raise ValueError('The original encoder changed')
    source = Path('scripts/live_memconflict_predecessor_trial.py')
    if file_hash(source) != original['code_sha256']:
        raise ValueError('The original retrieval implementation changed')
    cases, histories = load_sample(args.cohort, args.data)
    reference_rows = {case_key(row): row for row in reference['rows'] if selected(row)}
    pinned = read_json(args.checkpoint_protocol)
    if pinned['model_revision'] != REVISION:
        raise ValueError('Expected the verified Qwen3.8-27B weights')
    for name in pinned['checkpoint_hashes']:
        path = args.model_dir / name
        if not path.is_file() or path.stat().st_mtime_ns > args.checkpoint_protocol.stat().st_mtime_ns:
            raise ValueError(f'Checkpoint changed since checksum verification: {name}')
    tokenizer_pins = reader_pins(args.tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    tokenizer.padding_side = 'left'

    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / 'results.json'
    if target.exists():
        raise FileExistsError(target)
    system = original['prompts'][ARM[1]]
    batch_size, answer_cap = original['batch_size'], original['answer_tokens']
    protocol = dict(
        started_at=started_at, cohort_sha256=COHORT_SHA, data_sha256=original['data_sha256'],
        reference_results_sha256=REFERENCE_SHA, retrieval_code_sha256=original['code_sha256'],
        encoder_sha256=original['encoder_sha256'], encoder_code_sha256=original['encoder_code_sha256'],
        code_sha256=file_hash(Path(__file__)), model=REPO, model_revision=REVISION,
        weights=pinned['weights'], tokenizer_sha256=tokenizer_pins['tokenizer_sha256'],
        template_sha256=tokenizer_pins['template_sha256'], precision='BF16', attention='eager',
        generation_eos_token_ids=pinned['generation_eos_token_ids'], do_sample=False, thinking=False,
        retrieval=ARM[0], reader=ARM[1], input_cap=ARM[2], prompt=system,
        answer_tokens=answer_cap, batch_size=batch_size, case_keys=[list(case_key(case)) for case in cases],
        input_source='recomputed index' if args.encoder else 'verified original 4B answer receipts',
        evaluation_protocol='historical_reader_replay',
        diagnostic_word_f1=args.diagnostic_word_f1,
    )
    write_json(args.output / 'protocol.json', protocol)
    phase_start = perf_counter()
    if args.encoder:
        rows, retrieval_timing = rebuild_rows(args, cases, histories, original, reference_rows, tokenizer)
        torch.cuda.empty_cache()
    else:
        rows = restore_rows(cases, reference_rows, args.receipts, system)
        retrieval_timing = dict(verified_receipt_load_seconds=perf_counter() - phase_start)
    if len(rows) != 32:
        raise ValueError('Expected 32 verified question prompts')
    for row in rows:
        old = reference_rows[case_key(row)]
        row['reference_4b'] = {key: old[key] for key in
                               ('answer', 'f1', 'exact', 'input_tokens', 'output_tokens')}
        for field in ('answer', 'f1', 'exact', 'output_tokens'):
            row.pop(field, None)
    write_json(args.output / 'verified-inputs.json', rows)

    print('OUR_27B_INPUTS_VERIFIED 32 question prompts', flush=True)
    print('OUR_27B_LOADING_READER', flush=True)
    phase_start = perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, local_files_only=True, device_map={'': 0}, dtype=torch.bfloat16,
        attn_implementation='eager',
    ).eval()
    device = next(model.parameters()).device
    if device.type != 'cuda':
        raise ValueError('Expected the reader on the accelerator')
    model.generation_config.eos_token_id = protocol['generation_eos_token_ids']
    model.generation_config.do_sample = False
    reader_load = perf_counter() - phase_start
    batches, generation_seconds = [], 0.0
    for offset in range(0, len(rows), batch_size):
        group = rows[offset:offset + batch_size]
        texts = [tokenizer.apply_chat_template(
            [dict(role='system', content=system), dict(role='user', content=row['message'])],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) for row in group]
        inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
        if inputs['attention_mask'].sum(dim=1).tolist() != [row['input_tokens'] for row in group]:
            raise ValueError('Generation input token counts differ from packed evidence')
        phase_start = perf_counter()
        with torch.inference_mode():
            result = model.generate(**inputs, do_sample=False, max_new_tokens=answer_cap,
                                    pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        duration = perf_counter() - phase_start
        generation_seconds += duration
        outputs = result[:, inputs['input_ids'].shape[1]:].tolist()
        for row, generated in zip(group, outputs, strict=True):
            finish = next((i + 1 for i, token in enumerate(generated)
                           if token in protocol['generation_eos_token_ids']), len(generated))
            answer = tokenizer.decode(generated[:finish], skip_special_tokens=True).strip()
            if args.diagnostic_word_f1:
                row['f1'], row['exact'] = word_metrics(answer, row['reference'])
            row.update(answer=answer, generated_tokens=finish,
                       output_tokens=len(tokenizer(answer, add_special_tokens=False).input_ids))
        batches.append(dict(cases=[list(case_key(row)) for row in group], seconds=duration))
        print(f'OUR_27B_GENERATED {offset+len(group)}/32 in {duration:.2f}s', flush=True)

    summary = dict(questions=len(rows), scoring_status='pending_official_answer_evaluation')
    if args.diagnostic_word_f1:
        baseline = [row['reference_4b'] for row in rows]
        summary.update(all=metrics(rows), reference_4b=metrics(baseline),
                       by_kind={kind: metrics([row for row in rows if row['kind'] == kind])
                                for kind in sorted({row['kind'] for row in rows})})
    timing = dict(**retrieval_timing, reader_load_seconds=reader_load,
                  generation_seconds=generation_seconds, elapsed_seconds=perf_counter() - start)
    completed_at = datetime.now(local_zone).isoformat(timespec='seconds')
    write_json(target.with_suffix('.tmp'), dict(protocol=protocol, completed_at=completed_at,
               summary=summary, timing=timing, batches=batches, rows=rows))
    target.with_suffix('.tmp').replace(target)
    print('OUR_27B_DONE 32 answers', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'data', 'reference', 'model-dir', 'tokenizer-dir',
                 'checkpoint-protocol', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--encoder', type=Path)
    source.add_argument('--receipts', type=Path)
    parser.add_argument('--diagnostic-word-f1', action='store_true',
                        help='Also report the historical project word-overlap metric')
    run(parser.parse_args())

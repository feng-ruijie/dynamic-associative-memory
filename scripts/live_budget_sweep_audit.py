"""Locate each version witness in the inputs of a registered memory-budget sweep."""
import argparse
from functools import partial
from hashlib import sha256
import re
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from associative_memory.cli import read_json, write_json
from scripts.memconflict_pool_audit import contains, tokens


SOURCE_MARKER = re.compile(r'^\[([^\]\n]+)\] turn (\d+) \| ', re.MULTILINE)


def answer_mentions(observed, value):
    if contains(observed, value):
        return True
    if not re.fullmatch(r'\d+ \d+', value):
        return False
    lower, upper = value.split()
    currency = r'(?: (?:yuan|dollars?|usd|rmb|cny))?'
    range_start = rf'between {lower}{currency} and|{lower}{currency} (?:to|through)'
    return bool(re.search(rf'(?:^| )(?:{range_start}) {upper}(?: |$)', observed))


def answer_flags(answer, expected, alternatives):
    observed = tokens(answer)
    exact = contains(observed, expected) and not any(contains(observed, value) for value in alternatives)
    target = answer_mentions(observed, expected)
    old = any(answer_mentions(observed, value) for value in alternatives)
    return dict(exact_correct=exact, correct=target and not old, wrong_version=old and not target,
                unknown=answer.strip().strip('.').casefold() == 'unknown')


def score_sweep(results):
    """Keep exact scores and include a second score that accepts equivalent range phrasing."""
    protocol = results['protocol']
    expected = {(index, width, view) for index in range(len(protocol['cases']))
                for width in protocol['widths'] for view in protocol['views']}
    rows = results['rows']
    if len(rows) != len(expected) or {(r['index'], r['width'], r['view']) for r in rows} != expected:
        raise ValueError('Expected all registered comparisons exactly once')

    scores = {}
    for row in rows:
        if 'error' in row:
            continue
        flags = answer_flags(row['answer'], row['expected'], row['alternatives'])
        if row['correct'] != flags['exact_correct']:
            raise ValueError('The exact score differs from the original run')
        scores[row['index'], row['width'], row['view']] = flags

    groups = []
    for width in protocol['widths']:
        for view in protocol['views']:
            group = [r for r in rows if (r['width'], r['view']) == (width, view)]
            valid = [r for r in group if 'error' not in r]
            flags = [scores[r['index'], width, view] for r in valid]
            input_counts = [r['input_tokens'] for r in group]
            groups.append(dict(width=width, view=view, n=len(group), completed=len(valid),
                               witness=sum(r['witness'] for r in group),
                               value_visible=sum(r['value_visible'] for r in group),
                               exact_correct=sum(f['exact_correct'] for f in flags),
                               correct=sum(f['correct'] for f in flags),
                               unknown=sum(f['unknown'] for f in flags),
                               wrong_version=sum(f['wrong_version'] for f in flags),
                               answer_cap=sum(r['output_tokens'] == protocol['answer_tokens'] for r in valid),
                               witness_wrong=sum(r['witness'] and not f['correct'] for r, f in zip(valid, flags)),
                               missing_witness_wrong=sum(not r['witness'] and not f['correct'] for r, f in zip(valid, flags)),
                               sum_input=sum(input_counts), mean_input=mean(input_counts),
                               min_input=min(input_counts), max_input=max(input_counts),
                               mean_evidence=mean(r['evidence_tokens'] for r in group),
                               sum_output=sum(r['output_tokens'] for r in valid),
                               mean_output=mean(r['output_tokens'] for r in valid) if valid else None,
                               median_first_token=median(r['first_token_s'] for r in valid) if valid else None,
                               median_generation=median(r['generation_s'] for r in valid) if valid else None,
                               peak_gpu_bytes=max((r['peak_gpu_bytes'] for r in valid), default=None)))
    return dict(groups=groups, scores=[dict(index=key[0], width=key[1], view=key[2], **flags)
                                      for key, flags in scores.items()])


def evidence_audit(retrieval):
    protocol = retrieval['protocol']
    evidence_by_case = {}
    comparisons = []
    for row in retrieval['rows']:
        case = protocol['cases'][row['index']]
        wanted = case['witnesses'][2 if row['kind'] == 'current' else 1]
        matches = list(SOURCE_MARKER.finditer(row['context']))
        if len(matches) != row['records']:
            raise ValueError(f"Record count differs in case {row['index']} / {row['width']} / {row['view']}")
        positions = {}
        originals = evidence_by_case.setdefault(row['index'], {})
        for position, match in enumerate(matches, 1):
            source_id = match[1]
            if source_id not in case['witnesses']:
                continue
            positions[source_id] = position
            next_match = matches[position] if position < len(matches) else None
            stop = next_match.start() if next_match else len(row['context'])
            if row['view'] == 'history':
                originals[source_id] = dict(turn=int(match[2]), text=row['context'][match.end():stop].rstrip('\n'))
        if (wanted in positions) != row['witness']:
            raise ValueError(f"Witness differs in case {row['index']}")
        comparisons.append(dict(index=row['index'], width=row['width'], view=row['view'],
                                target_position=positions.get(wanted),
                                version_positions=[positions.get(source_id) for source_id in case['witnesses']],
                                records=row['records']))
    return dict(cases=[dict(index=index, question=case['text'], expected=case['expected'],
                           witnesses=[evidence_by_case[index].get(source_id) for source_id in case['witnesses']])
                       for index, case in enumerate(protocol['cases'])], rows=comparisons)


def presentation_controls(row, case):
    """Keep the exact same statements selected by the version chain."""
    targets = case['witnesses']
    labels = {source: f'earlier in chain, latest [{targets[2]}] | ' for source in targets[:2]}
    labels[targets[2]] = 'latest in chain | '
    context = row['context']
    matches = list(SOURCE_MARKER.finditer(context))
    records = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() - 1 if index + 1 < len(matches) else len(context)
        raw = context[match.end():end]
        if match[1] in labels and not raw.startswith(labels[match[1]]):
            raise ValueError(f'Unexpected label for {match[1]}')
        records.append((int(match[2]), match[0] + raw.removeprefix(labels.get(match[1], ''))))
    if len(records) != row['records']:
        raise ValueError('Presentation control lost records')
    return {
        'linked_selection': '\n'.join(text for _, text in sorted(records)),
        'linked_order': '\n'.join(text for _, text in records),
    }


def ablate(retrieval_path, retrieval, audit, output, model_dir, sweep_path):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from scripts.live_budget_sweep_trial import blocked_sdpa
    from scripts.live_memory_trial import DcuModel, file_hash

    base = retrieval['protocol']
    plan = dict(retrieval_sha256=file_hash(retrieval_path), code_sha256=file_hash(Path(__file__)),
                sweep_code_sha256=base['code_sha256'], model_revision=base['revision'],
                weights=base['weights'], attention=base['attention'], precision=base['precision'],
                prompt=base['prompt'], answer_tokens=base['answer_tokens'],
                sweep_results_sha256=file_hash(sweep_path) if sweep_path is not None else None,
                extended_answer_tokens=2 * base['answer_tokens'],
                scope='Selection keeps linked retrieval and restores chronological order. Order removes labels '
                      'only. Oracle uses just the annotated three original turns as a reader check. Repeat '
                      'wrong answers that reached the output cap with a longer generation allowance.')
    output.mkdir(parents=True, exist_ok=True)
    registered = output/'protocol.json'
    if registered.is_file() and read_json(registered) != plan:
        raise ValueError('The presentation control protocol changed')
    write_json(registered, plan)
    controls = []
    for row in retrieval['rows']:
        if row['view'] != 'versions' or row['width'] >= 1000:
            continue
        case = base['cases'][row['index']]
        for variant, context in presentation_controls(row, case).items():
            controls.append((row, variant, context, plan['answer_tokens']))
        if row['width'] == 6:
            witnesses = audit['cases'][row['index']]['witnesses']
            context = '\n'.join(f"[{source}] turn {part['turn']} | {part['text']}"
                                for source, part in zip(case['witnesses'], witnesses, strict=True))
            controls.append((row, 'annotated_sources', context, plan['answer_tokens']))

    if sweep_path is not None:
        sweep = read_json(sweep_path)
        if sweep['protocol'] != base:
            raise ValueError('The completed sweep and the retrieval protocol differ')
        contexts = {(r['index'], r['width'], r['view']): r for r in retrieval['rows']}
        for row in sweep['rows']:
            if row.get('output_tokens') != plan['answer_tokens']:
                continue
            if answer_flags(row['answer'], row['expected'], row['alternatives'])['correct']:
                continue
            replay = contexts[row['index'], row['width'], row['view']]
            if row['context_sha256'] != sha256(replay['context'].encode()).hexdigest():
                raise ValueError('The capped output did not match the replay input')
            controls.append((replay, 'longer_answer_' + row['view'], replay['context'], plan['extended_answer_tokens']))

    reader = DcuModel(model_dir, output/'receipts')
    reader.model.set_attn_implementation('sdpa')
    if reader.model.config.text_config._attn_implementation != 'sdpa':
        raise ValueError('Presentation control needs the same attention backend as the sweep')
    sdpa = partial(blocked_sdpa, torch, torch.nn.functional.scaled_dot_product_attention)
    rows = []
    with sdpa_kernel(SDPBackend.MATH), patch.object(torch.nn.functional, 'scaled_dot_product_attention', sdpa):
        for row, variant, context, answer_tokens in controls:
            message = context + f"\nTurn boundary: {row['boundary']}.\nQuestion: {row['question']}"
            chat = [dict(role='system', content=base['prompt']), dict(role='user', content=message)]
            encoded = reader.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                                          enable_thinking=False, return_dict=True)
            reply = reader.generate(base['prompt'], message, answer_tokens)
            has_target = variant == 'annotated_sources' or row['witness']
            rows.append(dict(index=row['index'], width=3 if variant == 'annotated_sources' else row['width'],
                             variant=variant, answer=reply, witness=has_target, input_tokens=len(encoded['input_ids']),
                             max_answer_tokens=answer_tokens,
                             **answer_flags(reply, row['expected'], row['alternatives'])))
            print(row['index'], row['width'], variant, len(rows), flush=True)
    write_json(output/'results.json', dict(protocol=plan, rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('retrieval', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ablation-output', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--sweep-results', type=Path)
    args = parser.parse_args()
    if (args.ablation_output is None) != (args.model_dir is None):
        parser.error('Provide both --ablation-output and --model-dir to run the presentation controls')
    retrieved = read_json(args.retrieval)
    audit = evidence_audit(retrieved)
    write_json(args.output, audit)
    if args.ablation_output is not None:
        ablate(args.retrieval, retrieved, audit, args.ablation_output, args.model_dir, args.sweep_results)

"""Measure 4B batch throughput on a fixed set of actual memory questions."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from associative_memory.cli import read_json, write_json
from associative_memory.official_pilot import SOURCE, digest
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES
from scripts.partial_revision_trial import PROMPT


BATCHES = (1, 2, 4, 8)
LIMIT = 72


def register(retrieval_path, out):
    retrieval = read_json(retrieval_path)
    if retrieval['protocol']['source_sha256'] != digest(SOURCE):
        raise ValueError('The source dataset changed')
    corpus = {scene['sample_id']: scene['qa'] for scene in read_json(SOURCE)}
    requests = []
    for row in retrieval['cases'][:8]:
        for task in ('changed', 'preserved'):
            arm = 'fragment_edit' if task == 'changed' else 'whole_turn'
            context = row['tasks'][task][arm]['context']
            index = row[task]
            question = corpus[row['namespace']][index]['question']
            requests.append(dict(namespace=row['namespace'], index=index, task=task, arm=arm,
                                 user=context+'\nQuestion: '+question, context_sha256=sha256(context.encode()).hexdigest()))
    if len(requests) != 16:
        raise ValueError('Expected exactly 16 frozen generation requests')
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(source_retrieval_sha256=digest(retrieval_path), code_sha256=digest(Path(__file__)),
                weight_shas=list(SHARD_HASHES), revision=MODEL_REVISION, precision='BF16',
                prompt=PROMPT, requests=requests, batches=list(BATCHES), output_tokens=LIMIT, decoding='greedy')
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed) != plan:
        raise ValueError('The batch benchmark registration changed')
    if not fixed.exists():
        write_json(fixed, plan)
    return plan


def prepare(model, plan):
    messages = [[dict(role='system', content=plan['prompt']), dict(role='user', content=r['user'])]
                for r in plan['requests']]
    prompts = [model.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
               enable_thinking=False) for m in messages]
    for m, prompt in zip(messages, prompts):
        old = model.tokenizer.apply_chat_template(m, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, return_dict=True)['input_ids']
        if old != model.tokenizer(prompt, add_special_tokens=False)['input_ids']:
            raise ValueError('Batch rendering differs from the serial message tokens')
    model.tokenizer.padding_side = 'left'
    if model.tokenizer.pad_token_id is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token
    return prompts


def generate(model, prompts):
    tokens = model.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors='pt').to(model.device)
    with model.torch.inference_mode():
        output = model.model.generate(**tokens, do_sample=False, max_new_tokens=LIMIT,
                                      pad_token_id=model.tokenizer.pad_token_id)
    model.torch.cuda.synchronize()
    end = set(model.tokenizer.all_special_ids)
    rows = []
    for sequence in output[:, tokens['input_ids'].shape[1]:].tolist():
        actual = next((i for i, t in enumerate(sequence) if t in end), len(sequence))
        rows.append(dict(text=model.tokenizer.decode(sequence, skip_special_tokens=True).strip(), tokens=actual))
    return rows


def benchmark(model, prompts, batch_size):
    model.torch.cuda.reset_peak_memory_stats(model.device)
    outputs = []
    start = perf_counter()
    for part in range(0, len(prompts), batch_size):
        outputs.extend(generate(model, prompts[part:part+batch_size]))
        print('batch', batch_size, 'progress', len(outputs), '/', len(prompts), flush=True)
    seconds = perf_counter() - start
    return dict(seconds=seconds, questions_per_second=len(outputs)/seconds,
                generated_tokens_per_second=sum(r['tokens'] for r in outputs)/seconds,
                peak_gib=model.torch.cuda.max_memory_allocated(model.device)/2**30, outputs=outputs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--retrieval', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    plan = register(args.retrieval, args.output)
    model = DcuModel(args.model_dir, args.output/'unused_serial_receipts')
    prompts = prepare(model, plan)
    generate(model, prompts[:1])
    results = {}
    for n in BATCHES:
        results[str(n)] = benchmark(model, prompts, n)
    base = results['1']
    for n, result in results.items():
        result['identical_texts'] = sum(a['text']==b['text'] for a,b in zip(base['outputs'], result['outputs']))
        result['speedup'] = base['seconds']/result['seconds']
    write_json(args.output/'scores.json', dict(protocol=plan, results=results, device=model.torch.cuda.get_device_name(model.device)))
    print({n:{k:v for k,v in r.items() if k!='outputs'} for n,r in results.items()}, flush=True)

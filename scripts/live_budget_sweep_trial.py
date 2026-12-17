"""Measure evidence coverage and answer quality at four memory limits on one fixed cohort."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_priority_trial import PROMPT
from scripts.memconflict_pool_audit import contains, tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA

WIDTHS = (6, 12, 24, 1000)
VIEWS = ('history', 'versions')
ANSWER_TOKENS = 32
QUERY_BLOCK_TOKENS = 512


def prepare(args):
    prior = read_json(args.prior)
    if file_hash(args.data) != DATA_SHA:
        raise ValueError('Unexpected MemConflict source')
    cases = []
    # One example per persona in each of the two main question types. Select by position, without answer scores.
    for kind in ('current', 'previous'):
        picked = set()
        for row in prior['cases']:
            if row['kind'] == kind and row['persona'] not in picked and row['arms']['raw']['as_of'] >= 1000:
                picked.add(row['persona'])
                cases.append({k:v for k,v in row.items() if k != 'arms'})
    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(source_sha256=DATA_SHA, prior_sha256=file_hash(args.prior), code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path('associative_memory/live_memory.py')), revision=MODEL_REVISION,
                weights=list(SHARD_HASHES), encoder_sha256=EMBED_SHA, precision='BF16', batch_size=1,
                attention='sdpa_math_query_blocks', query_block_tokens=QUERY_BLOCK_TOKENS,
                widths=list(WIDTHS), views=list(VIEWS), byte_cap=50_000_000,
                answer_tokens=ANSWER_TOKENS, prompt=PROMPT, cases=cases,
                scope='First eligible question per persona and type, in the registered order. All questions '
                      'have been asked after at least 1000 turns. Both retrieval modes use identical raw '
                      'histories and confirmed version links. Citation and value presence are evidence proxies.')
    registered = args.output/'protocol.json'
    if registered.is_file() and read_json(registered) != plan:
        raise ValueError('The registered benchmark changed')
    write_json(registered, plan)
    if (args.output/'retrieval.json').is_file():
        return plan
    if args.prepared_retrieval is not None:
        prepared = read_json(args.prepared_retrieval)
        inference_fields = {'attention', 'query_block_tokens', 'code_sha256'}
        retrieval_fields = plan.keys() - inference_fields
        if any(prepared['protocol'].get(key) != plan[key] for key in retrieval_fields):
            raise ValueError('Cached inputs do not match the retrieval protocol')
        write_json(args.output/'retrieval.json', dict(protocol=plan, rows=prepared['rows']))
        return plan
    with args.data.open(encoding='utf-8') as file:
        personas = {i:json.loads(line) for i,line in enumerate(file) if i in {r['persona'] for r in cases}}
    encoder = get_encoder(args.encoder)
    rows = []
    for index, case in enumerate(cases):
        first,middle,latest=case['witnesses']
        links={middle:first,latest:middle}
        wanted = latest if case['kind']=='current' else middle
        with LiveMemory(':memory:') as memory:
            for source in user_notes(personas[case['persona']]):
                sid=source['id']
                boundary=memory.append('budget',sid,source['text'],replaces=links.get(sid))
                if sid==latest:
                    break
            for width in WIDTHS:
                for view in VIEWS:
                    start=perf_counter()
                    found=memory.recall('budget',case['text'],view=view,limit=width,budget_bytes=plan['byte_cap'],
                                        encoder=encoder,follow_possible=False)
                    elapsed=perf_counter()-start
                    context=found['context']
                    rows.append(dict(index=index,width=width,view=view,kind=case['kind'],persona=case['persona'],
                                    question=case['text'],expected=case['expected'],alternatives=case['alternatives'],
                                    boundary=boundary,context=context,records=len(found['source_ids']),
                                    context_bytes=len(context.encode()),retrieval_s=elapsed,
                                    witness= wanted in found['source_ids'], value_visible=contains(tokens(context),case['expected'])))
        print('RETRIEVED', index, case['persona'], case['kind'], flush=True)
    write_json(args.output/'retrieval.json',dict(protocol=plan,rows=rows))
    return plan


def blocked_sdpa(torch, original, query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, *, scale=None, enable_gqa=False):
    """Evaluate full attention in query blocks to bound the size of the score tensor."""
    options = dict(dropout_p=dropout_p, scale=scale, enable_gqa=enable_gqa)
    length = query.shape[-2]
    if length <= QUERY_BLOCK_TOKENS:
        return original(query, key, value, attn_mask, is_causal=is_causal, **options)
    outputs = []
    for start in range(0, length, QUERY_BLOCK_TOKENS):
        stop = min(start + QUERY_BLOCK_TOKENS, length)
        mask = attn_mask
        keys, values = key, value
        if is_causal:
            prefix = min(stop, key.shape[-2])
            positions = torch.arange(start, stop, device=query.device)
            mask = positions[:, None] >= torch.arange(prefix, device=query.device)
            keys, values = key[..., :prefix, :], value[..., :prefix, :]
        elif mask is not None and mask.shape[-2] != 1:
            mask = mask[..., start:stop, :]
        outputs.append(original(query[..., start:stop, :], keys, values, mask, **options))
    return torch.cat(outputs, dim=-2)


def inference(args,plan):
    import torch
    from functools import partial
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoModelForImageTextToText, AutoTokenizer, LogitsProcessor

    class FirstTokenClock(LogitsProcessor):
        elapsed=None

        def __call__(self,input_ids,scores):
            if self.elapsed is None:
                torch.cuda.synchronize()
                self.elapsed=perf_counter()-self.start
            return scores

    prepared=read_json(args.output/'retrieval.json')
    if prepared['protocol']!=plan:
        raise ValueError('Retrieved inputs differ from the protocol')
    for i,expected in enumerate(SHARD_HASHES,1):
        f=args.model_dir/f'model.safetensors-{i:05d}-of-00002.safetensors'
        if not f.with_name(f.name+'.sha256-'+expected).exists() and file_hash(f)!=expected:
            raise ValueError('Unexpected model shard')
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(args.model_dir,local_files_only=True,device_map={'':0},
                            dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    device=next(model.parameters()).device
    path=args.output/'predictions.jsonl'
    done={(r['index'],r['width'],r['view']) for r in [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]} if path.exists() else set()
    rows=prepared['rows']
    # Measure one full-size input early before completing the inexpensive batches.
    pilot=next(r for r in rows if r['width']==1000 and r['view']=='history')
    sdpa = partial(blocked_sdpa, torch, torch.nn.functional.scaled_dot_product_attention)
    with (path.open('a',encoding='utf-8',buffering=1) as log,
          sdpa_kernel(SDPBackend.MATH),
          patch.object(torch.nn.functional, 'scaled_dot_product_attention', sdpa)):
        for row in [pilot, *[r for r in rows if r is not pilot]]:
            key=(row['index'],row['width'],row['view'])
            if key in done:
                continue
            print('START',*key, 'turns',row['records'],flush=True)
            evidence=row['context']
            message=evidence+f"\nTurn boundary: {row['boundary']}.\nQuestion: {row['question']}"
            load_start=perf_counter()
            prepared_input=tokenizer.apply_chat_template([dict(role='system',content=PROMPT),dict(role='user',content=message)],
                                tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,
                                return_tensors='pt').to(device)
            size=prepared_input['input_ids'].shape[-1]
            stats={k:v for k,v in row.items() if k!='context'}
            stats.update(input_tokens=size,evidence_tokens=len(tokenizer(evidence,add_special_tokens=False).input_ids),
                         tokenize_s=perf_counter()-load_start,context_sha256=sha256(evidence.encode()).hexdigest())
            clock=FirstTokenClock()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            clock.start=perf_counter()
            try:
                with torch.inference_mode():
                    result=model.generate(**prepared_input,do_sample=False,max_new_tokens=ANSWER_TOKENS,
                                         pad_token_id=tokenizer.eos_token_id,logits_processor=[clock])
                torch.cuda.synchronize()
                answer=tokenizer.decode(result[0,size:],skip_special_tokens=True).strip()
                actual=tokens(answer)
                expected=contains(actual,row['expected'])
                wrong=any(contains(actual,value) for value in row['alternatives'])
                stats.update(answer=answer,correct=expected and not wrong,wrong_version=wrong and not expected,
                             unknown=answer.strip().strip('.').casefold()=='unknown',
                             output_tokens=result.shape[-1]-size,generation_s=perf_counter()-clock.start,
                             first_token_s=clock.elapsed,peak_gpu_bytes=torch.cuda.max_memory_allocated())
            except (RuntimeError, ValueError) as error:
                stats.update(error=f'{type(error).__name__}: {error}',generation_s=perf_counter()-clock.start)
                torch.cuda.empty_cache()
            log.write(json.dumps(stats,ensure_ascii=False)+'\n')
            done.add(key)
            print('RESULT',*key,'tokens',size,'seconds',round(stats['generation_s'],2),
                  'ok' if 'error' not in stats else stats['error'],flush=True)
    predictions=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    summary={}
    for width in WIDTHS:
        summary[str(width)]={}
        for view in VIEWS:
            group=[r for r in predictions if r['width']==width and r['view']==view]
            valid=[r for r in group if 'error' not in r]
            summary[str(width)][view]=dict(n=len(group),completed=len(valid),witness=sum(r['witness'] for r in group),
                 value_visible=sum(r['value_visible'] for r in group),correct=sum(r['correct'] for r in valid),
                 unknown=sum(r['unknown'] for r in valid),wrong_version=sum(r['wrong_version'] for r in valid),
                 average_input_tokens=mean(r['input_tokens'] for r in group) if group else None,
                 average_evidence_tokens=mean(r['evidence_tokens'] for r in group) if group else None,
                 average_output_tokens=mean(r['output_tokens'] for r in valid) if valid else None,
                 average_generation_s=mean(r['generation_s'] for r in valid) if valid else None)
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rows=predictions))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepared-retrieval',type=Path)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    args=parser.parse_args()
    inference(args,prepare(args))

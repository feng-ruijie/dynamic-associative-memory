"""Replay frozen LightMem writer failures and probe each resulting Qdrant collection."""
import importlib.util
import logging
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from associative_memory.cli import read_json, write_json
from scripts.live_memory_trial import file_hash


def generate(reader, cases, limit, eos, out):
    from transformers import StoppingCriteria, StoppingCriteriaList
    tok = reader.tokenizer
    tok.padding_side = 'left'
    texts = [tok.apply_chat_template([dict(role='system',content=c['system']),
                                      dict(role='user',content=c['input'])], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for c in cases]
    batch = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(reader.device)
    sizes = batch.attention_mask.sum(dim=1).tolist()
    width = batch.input_ids.shape[1]
    done = set()
    started = perf_counter()

    class Progress(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            step = input_ids.shape[1] - width
            for idx, last in enumerate(input_ids[:, -1].tolist()):
                if idx not in done and (last in eos or step == limit):
                    ids = input_ids[idx, width:].tolist()
                    write_json(out / f'reply-{idx}.json', dict(
                        input_tokens=sizes[idx], generated_tokens=len(ids), reached_limit=last not in eos,
                        reply=tok.decode(ids, skip_special_tokens=True).strip(), seconds_to_completion=perf_counter()-started))
                    done.add(idx)
                    print('LIGHTMEM_REPLY', idx, step, flush=True)
            if step % 256 == 0:
                print('LIGHTMEM_DECODE', step, 'finished', len(done), flush=True)
            return reader.torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=reader.torch.bool)

    with reader.torch.inference_mode():
        reader.model.generate(**batch, do_sample=False, max_new_tokens=limit, eos_token_id=eos,
                              pad_token_id=tok.pad_token_id, stopping_criteria=StoppingCriteriaList([Progress()]))
    if len(done) != len(cases):
        raise RuntimeError('Missing generated replies')
    return perf_counter() - started


def conversion_for(prompt):
    metadata = {}
    for line in prompt.splitlines():
        topic = re.fullmatch(r'--- Topic (\d+) ---', line)
        if topic:
            topic_id = int(topic[1])
        message = re.match(r'^\[([^,]+), ([^\]]+)\] (\d+)\.user:', line)
        if message:
            idx = int(message[3])
            if idx in metadata:
                raise ValueError('Duplicate source ID')
            metadata[idx] = (message[1],message[2],topic_id)
    size = 2*max(metadata)+1
    dates, weekdays, speakers, topics = [None]*size, [None]*size, [None]*size, {}
    for idx,(date,weekday,topic) in metadata.items():
        dates[2*idx],weekdays[2*idx],topics[2*idx] = date,weekday,topic
        speakers[2*idx] = dict(speaker_id='user',speaker_name='user',dia_id=f'source-{idx}')
    return dict(timestamps_list=dates,weekday_list=weekdays,speaker_list=speakers,topic_id_map=topics,
                valid_source_ids=[set(metadata)],max_source_ids=[max(metadata)])


def inspect_writes(out, cases, generated, upstream, trial):
    import transformers
    from transformers import tokenization_utils,tokenization_utils_fast
    tokenization_utils.PreTrainedTokenizer = transformers.PreTrainedTokenizer
    tokenization_utils_fast.PreTrainedTokenizerFast = transformers.PreTrainedTokenizerFast
    sys.path.insert(0,str((upstream/'src').resolve()))
    import lightmem.memory.lightmem as native
    from lightmem.memory.utils import clean_response
    from lightmem.factory.text_embedder.huggingface import TextEmbedderHuggingface
    from lightmem.factory.retriever.embeddingretriever.qdrant import Qdrant
    from lightmem.configs.retriever.embeddingretriever.qdrant import QdrantConfig

    embedder = TextEmbedderHuggingface(SimpleNamespace(huggingface_base_url=None,
        model='.local/scnet_models/all-MiniLM-L6-v2',model_kwargs=dict(device='cpu',local_files_only=True),
        embedding_dims=384))
    rows = []
    for idx,(case,reply) in enumerate(zip(cases,generated,strict=True)):
        row = dict(case=case['name'], **reply)
        rows.append(row)
        try:
            if reply['reached_limit']:
                raise ValueError('Writer reached its output limit')
            text,_,n = trial.checked_facts(reply['reply'])
            if not n:
                raise ValueError('No facts for a known nonempty input')
            facts = clean_response(text)
            conversion = conversion_for(case['input'])
            if not all(f['source_id'] in conversion['valid_source_ids'][0] for f in facts):
                raise ValueError('Fact points outside its input segment')
        except ValueError as error:
            row.update(valid=False,reason=str(error))
            continue
        memory = native.LightMemory.__new__(native.LightMemory)
        memory.config = SimpleNamespace(index_strategy='embedding')
        memory.logger = logging.getLogger('long_write')
        memory.text_embedder = embedder
        db = out/'qdrant'/case['name']
        db.parent.mkdir(exist_ok=True)
        config = QdrantConfig(collection_name='lightmem',embedding_model_dims=384,path=str(db),on_disk=True)
        memory.embedding_retriever = Qdrant(config)
        replies = [dict(cleaned_result=facts,input_prompt=case['input'],output_prompt=text)]
        row['indexed'] = trial.write_verified_session(memory,native,replies,conversion)
        found = []
        search = memory.embedding_retriever.search
        def observe(*args,**kwargs):
            items = search(*args,**kwargs)
            found.extend(items)
            return items
        memory.embedding_retriever.search = observe
        memory.retrieve(case['question'],limit=3)
        matches = lambda fact: any(term.casefold() in fact.casefold() for term in case['terms'])
        top = [dict(rank=i, fact=x['payload']['memory'],source=x['payload'].get('anchor_dia_id'))
               for i,x in enumerate(found,1)]
        good_sources = {f'source-{i}' for i in case['source_ids']}
        rank = next((x['rank'] for x in top if x['source'] in good_sources and matches(x['fact'])),None)
        row.update(valid=True, source_ids_verified=True, question=case['question'],top_three=top,hit_rank=rank,
                   extracted_target=any(f['source_id'] in case['source_ids'] and matches(f['fact']) for f in facts))
        memory.embedding_retriever.client.close()
        print('LIGHTMEM_INDEXED', idx, row['indexed'], 'hit', rank, flush=True)
    return rows


def run(reader, out, load_seconds):
    from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES
    spec = importlib.util.spec_from_file_location("probe_trial",out/"trial.py")
    trial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)
    REVISION = trial.REVISION
    fixture = read_json(out/'fixtures.json')
    cases = fixture['cases']
    upstream = Path('.local/baselines/lightmem-upstream')
    if subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()!=REVISION:
        raise RuntimeError('Upstream revision changed')
    for case in cases:
        path = Path('runs/scnet-live-lightmem-nonchange/full/receipts')/case['receipt']
        row = read_json(path)
        slot = case['position']
        assert file_hash(path) == case['receipt_sha256'] and row['request']['limit']==512
        assert row['request']['questions'][slot]==case['input'] and row['request']['prompt']==case['system']
    eos = list(dict.fromkeys([reader.tokenizer.eos_token_id,reader.tokenizer.pad_token_id]))
    protocol = dict(upstream=REVISION,model='Qwen3.5-4B',revision=MODEL_REVISION,weights=list(SHARD_HASHES),
        precision='BF16',attention='eager',thinking=False,do_sample=False,eos=eos,batch=len(cases),
        max_output=16000,inputs_sha256=file_hash(out/'fixtures.json'),api_calls=0,
        scope='Frozen writer inputs. Each input has its own LightMem collection. Probe terms are only used after generation.')
    write_json(out/'protocol.json',protocol)
    print('LIGHTMEM_GENERATING',len(cases),'cap',16000,flush=True)
    seconds = generate(reader,cases,16000,eos,out)
    generated = [read_json(out/f'reply-{i}.json') for i in range(len(cases))]
    write_json(out/'generation.json',dict(seconds=seconds,model_load_seconds=load_seconds))
    start = perf_counter()
    rows = inspect_writes(out,cases,generated,upstream,trial)
    write_json(out/'results.json',dict(protocol=protocol,model_load_seconds=load_seconds,generation_seconds=seconds,
        indexing_and_retrieval_seconds=perf_counter()-start, rows=rows))
    print('LIGHTMEM_LONG_DONE',len(rows),flush=True)

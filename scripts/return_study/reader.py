"""Air-gapped prompt reader. The only task input here is an opaque key and a prompt."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys, os, json


def now():
    return datetime.now().astimezone().isoformat()


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def put(path, item):
    with path.open('x',encoding='utf8') as out:
        json.dump(item, out, ensure_ascii=False)


def run(folder):
    started = perf_counter()
    spec = json.loads((folder/'lock.json').read_bytes())
    assert spec['jobs'] == digest(folder/'jobs.json') and spec['reader'] == digest(Path(__file__))
    assert not (folder/'labels.json').exists() and not (folder/'evidence.json').exists()
    assert not (folder/'finished.json').exists()
    jobs = json.loads((folder/'jobs.json').read_bytes())
    output = folder/'raw.jsonl'
    done = {}
    if output.exists():
        for line in output.read_text(encoding='utf8').splitlines():
            record = json.loads(line)
            assert record['lock'] == digest(folder/'lock.json')
            for r in record['rows']:
                assert r['key'] not in done
                done[r['key']] = r
    todo = [j for j in jobs['tasks'] if j['key'] not in done]
    assert len(done)+len(todo)==len(jobs['tasks'])==spec['n']
    print(now(),'loading',len(todo),'remaining',flush=True)
    import torch, transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    path = Path('.local/scnet_models')/spec['model']
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True, device_map={'':0},
                        dtype=torch.bfloat16,attn_implementation='eager').eval()
    param = next(model.parameters())
    assert param.dtype == torch.bfloat16 and param.device.type == 'cuda'
    limits = spec['max_new_tokens']
    stops = model.generation_config.eos_token_id
    stops = list(dict.fromkeys((stops if isinstance(stops,list) else [stops])+[tok.eos_token_id,tok.pad_token_id]))
    def render(job):
        messages = [dict(role='system',content=jobs['system']),dict(role='user',content=job['user'])]
        return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    # Group similar lengths only to limit padding. Do not alter or trim requests.
    work = sorted(((job['key'],render(job)) for job in todo), key=lambda j:len(j[1]))
    env = dict(start=now(),python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
               accelerator=torch.cuda.get_device_name(0), model=spec['model'], attention='eager',
               weights={p.name:p.stat().st_size for p in sorted(path.glob('*.safetensors'))},
               tokenizer=digest(path/'tokenizer.json'),config=digest(path/'config.json'),
               dtype=str(param.dtype),dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),
               load_seconds=perf_counter()-started,resumed=len(done))
    put(folder/f"environment-{len(done)}.json",env)
    print(now(),env,flush=True)
    def generate(batch):
        x = tok([m for _,m in batch],add_special_tokens=False,padding=True,truncation=False,
                return_tensors='pt').to(model.device)
        width = x.input_ids.shape[1]
        if width + limits > spec['context']:
            raise ValueError(f'No truncation allowed {width}+{limits}')
        before = perf_counter()
        with torch.inference_mode():
            y = model.generate(**x,do_sample=False,max_new_tokens=limits,
                               pad_token_id=tok.pad_token_id,eos_token_id=stops)
        torch.cuda.synchronize()
        elapsed = perf_counter()-before
        rows = []
        for (key,_), seq, n in zip(batch,y[:,width:].tolist(),x.attention_mask.sum(1).tolist(),strict=True):
            pos = next((i for i,v in enumerate(seq) if v in stops),None)
            ids = seq if pos is None else seq[:pos+1]
            rows.append(dict(key=key,input_tokens=n,output_tokens=len(ids),raw_ids=ids,
                             output=tok.decode(ids,skip_special_tokens=True),
                             finish='length' if pos is None else 'eos'))
        return dict(rows=rows,width=width,seconds=elapsed,done=now(),lock=digest(folder/'lock.json'))
    def step(batch):
        try:
            item = generate(batch)
        except torch.OutOfMemoryError:
            if len(batch)==1:
                raise
            item = None
        if item is None:
            print(now(),'OOM without output, split batch',len(batch),flush=True)
            torch.cuda.empty_cache()
            half = len(batch)//2
            step(batch[:half])
            step(batch[half:])
            return
        with output.open('a',encoding='utf8') as out:
            out.write(json.dumps(item,ensure_ascii=False,separators=(',',':'))+'\n')
            out.flush()
            os.fsync(out.fileno())
        for row in item['rows']:
            assert row['key'] not in done
            done[row['key']] = row
        print(now(),len(done),'/',spec['n'],'width',item['width'],'out',max(r['output_tokens'] for r in item['rows']),
              'sec',round(item['seconds'],2),'caps',sum(r['finish']=='length' for r in item['rows']),flush=True)
    size = spec['batch']
    for pos in range(0,len(work),size):
        step(work[pos:pos+size])
    assert len(done)==spec['n']
    final = dict(start=env['start'],done=now(),seconds=perf_counter()-started,n=len(done),
                 raw=digest(output),lock=digest(folder/'lock.json'),caps=sum(r['finish']=='length' for r in done.values()),
                 input_tokens=sum(r['input_tokens'] for r in done.values()),
                 output_tokens=sum(r['output_tokens'] for r in done.values()),llm_calls=len(done),api_cny=0)
    put(folder/'finished.json',final)
    print('FINISHED',final,flush=True)


if __name__ == '__main__':
    assert __debug__
    run(Path(sys.argv[1]))

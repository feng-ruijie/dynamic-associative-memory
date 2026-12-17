"""Batch upstream requests without changing messages or retrying returned answers."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter
import hashlib,json,os,sys


def now():
    return datetime.now().astimezone().isoformat()


def dumps(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def fingerprint(messages):
    return hashlib.sha256(dumps(messages).encode()).hexdigest()


def store(p,obj):
    if p.exists():
        if dumps(load(p))!=dumps(obj):
            raise FileExistsError(p)
        return
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        f.write(dumps(obj))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)


def append(p,row):
    with p.open('a',encoding='utf8') as f:
        f.write(dumps(row)+'\n')
        f.flush()
        os.fsync(f.fileno())


def load_model(path):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForImageTextToText
    t=perf_counter()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,device_map={'':0},
                dtype=torch.bfloat16,attn_implementation='eager').eval()
    assert next(model.parameters()).dtype==torch.bfloat16 and next(model.parameters()).device.type=='cuda'
    info=dict(model=path.name,torch=torch.__version__,transformers=transformers.__version__,python=sys.version,
          gpu=torch.cuda.get_device_name(0),seconds=perf_counter()-t,dtype='torch.bfloat16',
          dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),config=digest(path/'config.json'),
          tokenizer=digest(path/'tokenizer.json'),attn='eager',do_sample=False,thinking=False,truncation=False)
    return tok,model,info


def generate(model,tok,jobs,root,phase,*,limit=16000,context=32768,batch=12):
    import torch
    start=perf_counter()
    requests=root/(phase+'.requests.json')
    store(requests,jobs)
    lock=digest(requests)
    raw=root/(phase+'.jsonl')
    index={e['key']:e for e in jobs}
    done={}
    timers=[]
    assert len(index)==len(jobs)
    if raw.exists():
        with raw.open() as saved:
            for line in saved:
                data=json.loads(line)
                assert data['requests']==lock
                timers.append(data['seconds'])
                for row in data['rows']:
                    assert row['key'] not in done and row['hash']==fingerprint(index[row['key']]['messages'])
                    done[row['key']]=row
    def render(job):
        msg=job['messages']
        return tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    work=sorted([(e['key'],render(e)) for e in jobs if e['key'] not in done],key=lambda item:len(item[1]))
    stops=model.generation_config.eos_token_id
    stops=list(dict.fromkeys((stops if isinstance(stops,list) else [stops])+[tok.eos_token_id,tok.pad_token_id]))
    def infer(chunk):
        x=tok([s for k,s in chunk],padding=True,truncation=False,add_special_tokens=False,return_tensors='pt').to(model.device)
        width=int(x.input_ids.shape[1])
        assert width+limit<=context,(width,limit,context)
        t=perf_counter()
        with torch.inference_mode():
            y=model.generate(**x,do_sample=False,max_new_tokens=limit,
                   pad_token_id=tok.pad_token_id,eos_token_id=stops)
        torch.cuda.synchronize()
        seconds=perf_counter()-t
        rows=[]
        for (k,_),s,n in zip(chunk,y[:,width:].tolist(),x.attention_mask.sum(1).tolist(),strict=True):
            end=next((i for i,v in enumerate(s) if v in stops),None)
            seq=s if end is None else s[:end+1]
            rows.append(dict(key=k,hash=fingerprint(index[k]['messages']),output=tok.decode(seq,skip_special_tokens=True),
                  raw_ids=seq,finish='length' if end is None else 'eos',input_tokens=n,output_tokens=len(seq)))
        return dict(done=now(),seconds=seconds,requests=lock,rows=rows,limit=limit,width=width)
    def step(items):
        try:
            result=infer(items)
        except torch.OutOfMemoryError:
            if len(items)==1:
                raise
            result=None
        if result is None:
            print(now(),'OOM before response; reducing batch',len(items),flush=True)
            torch.cuda.empty_cache()
            mid=len(items)//2
            step(items[:mid])
            step(items[mid:])
            return
        append(raw,result)
        timers.append(result['seconds'])
        for row in result['rows']:
            assert row['key'] not in done
            done[row['key']]=row
        print(now(),root.name,phase,len(done),'/',len(jobs),'width',result['width'],
              'out',max(r['output_tokens'] for r in result['rows']),'sec',round(result['seconds'],2),
              'caps',sum(r['finish']=='length' for r in result['rows']),flush=True)
    for i in range(0,len(work),batch):
        step(work[i:i+batch])
    assert done.keys()==index.keys()
    summary=root/(phase+'.receipt.json')
    if not summary.exists():
        store(summary,dict(phase=phase,requests=lock,raw=digest(raw) if raw.exists() else None,done=now(),
             calls=len(done),generation_seconds=sum(timers),wall_current=perf_counter()-start,
             max_input=max((r['input_tokens'] for r in done.values()),default=0),
             max_output=max((r['output_tokens'] for r in done.values()),default=0),
             input_tokens=sum(r['input_tokens'] for r in done.values()),output_tokens=sum(r['output_tokens'] for r in done.values()),
             limit=limit,context=context,caps=sum(r['finish']=='length' for r in done.values()),api_cny=0))
    return done

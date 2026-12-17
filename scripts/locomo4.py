"""BF16 LoCoMo transport. Run inside an isolated SCNet output directory."""
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as Obj, ModuleType
import json
import os
import sys
import time

import torch
from associative_memory.cli import read_json, write_json
from associative_memory.model_cache import canonical
from associative_memory.usage_data import digest
from usage_bf16_build import load, LLM, WEIGHTS

ROOT = Path.cwd()
DATA = ROOT/'data/locomo/locomo10.json'
MINI = ROOT/'.local/scnet_models/all-MiniLM-L6-v2'
LIGHT = ROOT/'.local/baselines/lightmem-upstream'
LIMIT = 4096
WINDOW = 32768


def now():
    return datetime.now().astimezone().isoformat()


def stamp(path, value):
    tmp = path.with_suffix('.writing')
    write_json(tmp,value)
    tmp.replace(path)


def check_json(text, schema):
    def matches(x,s):
        kind=s['type']
        if kind=='array':
            return isinstance(x,list) and all(matches(i,s['items']) for i in x)
        if kind=='object':
            return (isinstance(x,dict) and set(s['required'])<=x.keys()
                    and (s.get('additionalProperties',True) or set(x)<=s['properties'].keys())
                    and all(matches(x[k],v) for k,v in s['properties'].items() if k in x))
        return type(x) is {'boolean':bool,'integer':int,'string':str}[kind] and (
            'enum' not in s or x in s['enum'])
    raw=text.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    if not matches(json.loads(raw),schema):
        raise ValueError('Schema mismatch')
    return raw


class Generate:
    def __init__(self, model, tok, out):
        self.model,self.tok,self.out=model,tok,out
        self.eos=list(dict.fromkeys([tok.eos_token_id,tok.pad_token_id]))
        self.grammar=None

    def allowed(self,schema):
        from transformers import tokenization_utils,PreTrainedTokenizerBase
        tokenization_utils.PreTrainedTokenizerBase=PreTrainedTokenizerBase
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (build_token_enforcer_tokenizer_data,
                                                              build_transformers_prefix_allowed_tokens_fn)
        if self.grammar is None:
            self.grammar=build_token_enforcer_tokenizer_data(self.tok)
        allowed=build_transformers_prefix_allowed_tokens_fn(self.grammar,JsonSchemaParser(schema))
        def enforce(i,seq):
            ids=allowed(i,seq)
            return [self.eos[0]] if self.eos[0] in ids else ids
        return enforce

    def infer(self, messages, limit, temperature=0., schema=None, seed=42):
        texts=[self.tok.apply_chat_template(m, tokenize=False,enable_thinking=False,
                                           add_generation_prompt=True) for m in messages]
        x=self.tok(texts,return_tensors='pt',padding=True,truncation=False,
                   add_special_tokens=False).to(self.model.device)
        width=x.input_ids.size(1)
        if width+limit>WINDOW:
            raise ValueError(f'Input {width} + output {limit} exceeds {WINDOW}')
        kwargs=dict(do_sample=bool(temperature),pad_token_id=self.tok.pad_token_id,
                    eos_token_id=self.eos,max_new_tokens=limit)
        if temperature:
            kwargs['temperature']=temperature
        if schema:
            kwargs['prefix_allowed_tokens_fn']=self.allowed(schema)
        torch.manual_seed(seed)
        start=time.perf_counter()
        with torch.inference_mode():
            y=self.model.generate(**x,**kwargs)
        ids=y[:,width:].tolist()
        elapsed=time.perf_counter()-start
        rows=[]
        for tokens,n,m in zip(ids,x.attention_mask.sum(1).tolist(),messages,strict=True):
            end=next((i for i,t in enumerate(tokens) if t in self.eos),None)
            seq=tokens if end is None else tokens[:end+1]
            rows.append(dict(messages=m,limit=limit,input_tokens=n,output_tokens=len(seq),padded=width,
                finish='length' if end is None else 'eos',stop=None if end is None else seq[-1],
                text=self.tok.decode(seq,skip_special_tokens=True).strip()))
        return dict(recorded=now(),seconds=elapsed,constrained=bool(schema),seed=seed,
                    temperature=temperature,rows=rows)

    def batch(self,phase,tag,messages,temperature=0.,schema=None,limit=LIMIT,strict=False,validate=None):
        folder=self.out/phase
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/(str(tag)+'.json')
        key=sha256(canonical([messages,temperature,schema,limit,strict]).encode()).hexdigest()
        if path.exists():
            saved=read_json(path)
            if saved['key']!=key:
                raise ValueError(f'Changed prompts: {path}')
            return saved['results']
        pending=list(range(len(messages)))
        results=[None]*len(messages)
        attempts=[]
        for trial in range(3):
            grammar=schema if strict or trial else None
            budget=limit if not trial else min(16000,limit*2)
            seed=int(sha256(f'42:{phase}:{tag}:{trial}'.encode()).hexdigest()[:8],16)
            part=self.infer([messages[i] for i in pending],budget,temperature,grammar,seed)
            attempts.append(part)
            retry=[]
            for i,row in zip(pending,part['rows'],strict=True):
                row['index']=i
                try:
                    if row['finish']!='eos' or not row['text']:
                        raise ValueError('Missing normal stop or empty output')
                    text=check_json(row['text'],schema) if schema else row['text']
                    if validate:
                        validate(text,i)
                    results[i]=text
                except (TypeError,ValueError,KeyError) as exc:
                    row['error']=str(exc)
                    retry.append(i)
            print(now(),phase,tag,'batch',len(pending),'retry',len(retry),'seconds',round(part['seconds'],2),
                  'max_out',max(r['output_tokens'] for r in part['rows']),flush=True,file=sys.__stdout__)
            if not retry:
                stamp(path,dict(key=key,schema=schema,attempts=attempts,results=results))
                return results
            stamp(path.with_suffix('.retry'),dict(key=key,schema=schema,attempts=attempts))
            pending=retry
        raise RuntimeError(f'Invalid outputs: {path}')


def author(out,cohort):
    import sentence_transformers,nltk
    torch.set_num_threads(2)
    if digest(MINI/'model.safetensors')!=cohort['encoder']['model_safetensors_sha256']:
        raise ValueError('MiniLM weights')
    mini=sentence_transformers.SentenceTransformer(str(MINI),device='cpu',local_files_only=True)
    sentence_transformers.SentenceTransformer=lambda *a,**k:mini
    nltk.download=lambda *a,**k:False
    def disabled(*a,**kw):
        raise RuntimeError('unused dependency')
    for lib,fn in [('bert_score','score'),('rouge_score','rouge_scorer'),('litellm','completion')]:
        mod=ModuleType(lib)
        setattr(mod,fn,disabled)
        sys.modules[lib]=mod
    import memory_layer as core, test_advanced as api, utils, load_dataset
    for module in (api,core,utils,load_dataset):
        if Path(module.__file__).resolve().parent!=out/'sources':
            raise ValueError(module.__file__)
    for metric in ('rouge_scores','bleu_scores','bert_scores'):
        setattr(utils,'calculate_'+metric,lambda *_:{})
    utils.calculate_meteor_score=utils.calculate_sentence_similarity=lambda *_:None
    utils.calculate_metrics=lambda *a:{k:v for k,v in api.calculate_metrics(*a).items() if k in ('exact_match','f1')}
    return Obj(core=core,api=api,utils=utils,loader=load_dataset,mini=mini)


def prepare(out,cohort,up):
    samples=up.loader.load_locomo_dataset(DATA)
    jobs=[]
    recorded=[]
    def collect(**kwargs):
        recorded.append(kwargs)
        return Obj(choices=[Obj(message=Obj(content='{"keywords":[],"tags":[],"context":""}'))])
    up.core.completion=collect
    controller=up.core.LLMController(backend='ollama',model='qwen3.5:4b')
    for ns,profile in cohort['cohorts'].items():
        sample=samples[profile['profile']]
        for session in sample.conversation.sessions.values():
            for turn in session.turns:
                content='Speaker '+turn.speaker+'says : '+turn.text
                up.core.MemoryNote.analyze_content(content,controller)
                jobs.append(dict(ns=ns,id=turn.dia_id,content=content,time=session.date_time))
    if len(jobs)!=len(recorded) or len(jobs)!=1557:
        raise ValueError('Unexpected turn count')
    schema=recorded[0]['response_format']['json_schema']['schema']
    for job,r in zip(jobs,recorded,strict=True):
        if r['response_format']['json_schema']['schema']!=schema or r['temperature']!=.7:
            raise ValueError('Mixed analysis protocol')
        job.update(messages=r['messages'])
    stamp(out/'amem/inputs.json',jobs)
    return jobs,schema


def run(out,model,tok,info):
    cohort=read_json(out/'cohort.json')
    if digest(DATA)!=cohort['source_sha256'] or any(digest(out/'sources'/f)!=h for f,h in cohort['files'].items()):
        raise ValueError('Dataset or A-MEM changed')
    cfg=dict(cohort=cohort,weights=WEIGHTS[1:],model=info,seed=42,thinking=False,window=WINDOW,
             output=LIMIT,lightmem_writer=16000,amem_k=10,amem_refresh_index=False,legacy_c5_reference=False,
             lightmem_combined_k=60,lightmem_categories=[1,2,3,4],lightmem_revision='80211869f55e9c2276a7e7f564356d6cb03b7d8c',
             primary='Common 96 category 1-4 questions, A-MEM score_prediction F1. Additional A-MEM C5 separately.',
             transport='local HF BF16, no cloud, eager attention, author prompts. Store EOS, retries, all tokens.',
             code=digest(Path(__file__)))
    if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=cfg:
        raise ValueError('Changed registration')
    stamp(out/'protocol.json',cfg)
    gen=Generate(model,tok,out)
    up=author(out,cohort)
    jobs,schema=prepare(out,cohort,up)
    print('Prepared',len(jobs),'original A-MEM turns',flush=True)
    for i in range(0,len(jobs),32):
        gen.batch('amem/analyze',f'{i:04}',[r['messages'] for r in jobs[i:i+32]],.7,schema)
    stamp(out/'amem/analysis-complete.json',dict(end=now(),n=len(jobs)))


if __name__=='__main__':
    if 'out' not in globals():
        out=Path(sys.argv[1]).resolve()
        model,tok,info=load(LLM)
    run(out,model,tok,info)

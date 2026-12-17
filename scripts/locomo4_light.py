"""LightMem LoCoMo, author turn flush, flat extraction, offline updates, combined top 60."""
from pathlib import Path
from types import SimpleNamespace as Obj, ModuleType
import json
import os
import subprocess
import sys
import time
import torch
from locomo4 import (ROOT, LIGHT, MINI, DATA, LLM, Generate, load, stamp, read_json,
                     digest, now, author)
import light_transport as transport

WRITER = 16000
COMPRESSOR = ROOT/'.local/scnet_models/llmlingua-2-bert-base-multilingual-cased-meetingbank'
EXPERIMENT = LIGHT/'experiments/locomo'


def setup(out,tok):
    if subprocess.check_output(['git','-C',str(LIGHT),'rev-parse','HEAD'],text=True).strip()!=transport.REVISION:
        raise ValueError('Unexpected LightMem checkout')
    if digest(DATA)!=read_json(out/'cohort.json')['source_sha256']:
        raise ValueError('LoCoMo changed')
    os.chdir(out/'lightmem')
    sys.path.insert(0,str(EXPERIMENT))
    native,_,_=transport.setup(LIGHT,Obj(tokenizer=tok),12,WRITER,False)
    import add_locomo as add
    from lightmem.factory.memory_manager.openai import OpenaiManager
    add.LLMLINGUA_MODEL_PATH=str(COMPRESSOR)
    add.EMBEDDING_MODEL_PATH=str(MINI)
    add.LLM_MODEL=LLM
    # Obtain the author's configuration without creating an external API client.
    add.LightMemory=Obj(from_config=lambda cfg:cfg)
    def create(ns,folder):
        cfg=add.load_lightmem(ns,'offline',Obj(extraction_mode='flat'),str(folder))
        cfg['text_embedder']['configs']['model_kwargs']=dict(device='cpu',local_files_only=True)
        cfg['memory_manager']=dict(model_name='transformers',configs=dict(
            model=str(ROOT/'.local/scnet_models'/LLM),max_tokens=WRITER,do_sample=False))
        cfg['logging']=dict(level='WARNING',file_enabled=False)
        stamp(folder/(ns+'.json'),cfg)
        mem=native.LightMemory.from_config(cfg)
        mem.manager._call_update_llm=OpenaiManager._call_update_llm.__get__(mem.manager)
        return mem
    return native,add,create


def collect(out):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'.local/scnet_models'/LLM,local_files_only=True)
    native,add,create=setup(out,tok)
    cohort=read_json(out/'cohort.json')
    raw=read_json(DATA)
    folder=Path('staging')
    folder.mkdir(exist_ok=True)
    start=time.perf_counter()
    stamp(Path('settings.json'),dict(start=now(),commit=transport.REVISION,compressor=digest(COMPRESSOR/'model.safetensors'),
          embedder=digest(MINI/'model.safetensors'),source={p.name:digest(p) for p in EXPERIMENT.glob('*.py')},
          transport=digest(Path(transport.__file__)),mode='flat',summary=False,offline_threshold=.9,
          combined_topk=60,source_filter='Author loader and native per-turn add_memory. Last turn flush only.',
          extraction='Collect independent requests, replay validated full outputs with original conversion metadata.'))
    for ns,spec in cohort['cohorts'].items():
        target=Path(ns+'-plan.json')
        if target.exists():
            continue
        native.GLOBAL_TOPIC_IDX=0
        item=raw[spec['profile']]
        if item['sample_id']!=ns:
            raise ValueError('Incorrect dialogue')
        memory=create(ns,folder)
        sessions,timestamps,_,_=add.extract_locomo_sessions(item['conversation'])
        schedule=[]
        original=native.convert_extraction_results_to_memory_entries
        def capture(extracted_results,**kw):
            kw.pop('logger',None)
            kw['valid_source_ids']=[sorted(x) for x in kw['valid_source_ids']]
            requests=[r['input_prompt'] for r in extracted_results]
            if not all(requests) or len(requests)!=len(kw['valid_source_ids']):
                raise ValueError('Incomplete extraction schedule')
            schedule.append(dict(messages=requests,conversion=kw))
            return []
        memory.manager.collect=set()
        native.convert_extraction_results_to_memory_entries=capture
        count=0
        for i,(session,ts) in enumerate(zip(sessions,timestamps,strict=True)):
            for j in range(0,len(session),2):
                turns=session[j:j+2]
                for m in turns:
                    m['time_stamp']=ts
                last=i==len(sessions)-1 and j==len(session)-2
                memory.add_memory(messages=turns,METADATA_GENERATE_PROMPT=add.METADATA_GENERATE_PROMPT_locomo,
                                  force_segment=last,force_extract=last)
                count+=1
            print(now(),ns,'sessions',i+1,'turns',count,'groups',len(schedule),flush=True)
        native.convert_extraction_results_to_memory_entries=original
        sent={(m[0]['content'],m[1]['content']) for s in schedule for m in s['messages']}
        if not sent or sent!=memory.manager.collect:
            raise ValueError('Missing requests')
        stamp(target,dict(ns=ns,turns=count,groups=schedule,requests=sum(len(s['messages']) for s in schedule),
                          cumulative_seconds=time.perf_counter()-start,recorded=now()))
        memory.embedding_retriever.client.close()
    print('LightMem segmentation complete',now(),flush=True)


if __name__=='__main__':
    collect(Path(sys.argv[1]).resolve())

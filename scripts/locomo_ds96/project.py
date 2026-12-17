"""Rebuild the retained-source graph, using the frozen project LoCoMo retrieval and reader."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import json
import time
import numpy as np
from ds_core import RUN,DATA,ROOT,MODEL,read,write,canonical,Client,snapshot,digest,assigned,output
from associative_memory.budget import tokenizer_fingerprint
from associative_memory.config import Config
from associative_memory.embedding import representation
from associative_memory.formation import form_retained_notes,link_memories
from associative_memory.model_cache import SemanticEncoder
from associative_memory.official_replication import raw_history
from associative_memory.reader import SHORT_READER
from associative_memory.retrieval import Retriever
from associative_memory.store import Store
from usage_bf16_build import ENC,WEIGHTS,load,embed


class Phase:
    """The two passes emit identical messages. No synthetic result enters the real store."""
    def __init__(self,api,ns):
        self.api=api
        self.ns=ns
        self.pending=[]
        self.replies=None
        self.position=0
        self.invalid=[]

    def chat(self,messages,schema,phase,limit):
        req=(messages,schema,phase)
        if self.replies is None:
            self.pending.append(req)
            return {'message':{'content':'{"notes":[],"links":[]}'}}
        i=self.position
        self.position+=1
        assert req==self.pending[i]
        txt=output(self.replies[i])
        # Preserve the raw text. Only a well-formed, grounded record can enter the graph.
        key='notes' if phase=='retained_notes' else 'links'
        import jsonschema
        try:
            obj=json.loads(txt)
            jsonschema.validate(obj,schema)
            if key=='notes' and len({x['source_id'] for x in obj[key]})!=len(obj[key]):
                raise ValueError('duplicate source')
        except (ValueError,jsonschema.ValidationError) as e:
            self.invalid.append(dict(phase=phase,idx=i,reason=type(e).__name__))
            txt=canonical({key:[]})
        return {'message':{'content':txt}}

    def execute(self):
        def invoke(i):
            messages,schema,phase=self.pending[i]
            return self.api.call('project',self.ns,phase,str(i),messages,0.,4096,schema=schema)
        self.replies=[]
        with ThreadPoolExecutor(max_workers=12) as pool:
            for i in range(0,len(self.pending),60):
                self.replies.extend(pool.map(invoke,range(i,min(i+60,len(self.pending)))))
                snapshot('project',self.ns,stage=self.pending[i][2],done=len(self.replies),total=len(self.pending))


def vectors(folder,name,model,tok,texts,encoder):
    f=folder/(name+'.npz')
    if not f.exists():
        embed(model,tok,texts,folder,name)
    with np.load(f) as a:
        assert a['texts'].tolist()==list(dict.fromkeys(texts))
        encoder.memory.update(zip(a['texts'].tolist(),a['vectors'],strict=True))


def build(api,model,tok,info,ns,sample,dest,cfg):
    start=time.perf_counter()
    facts=raw_history(sample)
    assert len(facts['namespaces'][0]['raw_interactions'])==api.plan['cohort'][ns]['turns']
    write(dest/'system.json',facts)
    notes=Phase(api,ns)
    with Store(':memory:') as tmp:
        form_retained_notes(tmp,notes,facts)
    notes.execute()
    with Store(':memory:') as db:
        audit=form_retained_notes(db,notes,facts)
        assert notes.position==len(notes.pending)
        records=db.list_nodes(ns)
        assert len(records)==api.plan['cohort'][ns]['turns']
        enc=SemanticEncoder(None)
        vectors(dest,'documents',model,tok,[t for n in records for t in (representation(n),n['content'])],enc)
        links=Phase(api,ns)
        with Store(':memory:') as tmp:
            db.conn.backup(tmp.conn)
            link_memories(tmp,links,enc,[ns])
        links.execute()
        n_edges=link_memories(db,links,enc,[ns])
        assert links.position==len(links.pending)
        rid=ns+'__compact_paired'
        db.create_run(rid,ns,'static',cfg.to_dict())
        before=db.state_hash(ns,rid)
        with Store(dest/'graph.sqlite') as target:
            db.conn.backup(target.conn)
        write(dest/'build.json',dict(seconds=time.perf_counter()-start,formation=audit,links=n_edges,
                invalid=notes.invalid+links.invalid,state=before,embedding=info,config=cfg.to_dict(),
                generator=MODEL,sha256=digest(dest/'graph.sqlite'),
                provenance='Builder version and rationale strings inside the historical edge serializer are legacy labels. All LLM calls in this build used DeepSeek Flash.'))
        class Keys:
            def embed(self,items):
                return np.zeros((len(items),1))
        query_keys=SemanticEncoder(Keys())
        indices=api.plan['cohort'][ns]['indices']
        for idx in indices:
            query_keys.encode(sample['qa'][idx]['question'])
        vectors(dest,'queries',model,tok,list(query_keys.memory),enc)
        engine=Retriever(db,enc,cfg)
        rows=[]
        for idx in indices:
            q=sample['qa'][idx]
            result=engine.retrieve(rid,q['question'])
            assert result['context_tokens']<=2000
            rows.append(dict(ns=ns,index=idx,question=q['question'],category=q['category'],retrieval=result))
        assert db.state_hash(ns,rid)==before
        write(dest/'retrieval.json',rows)


def run(api):
    source=read(DATA)
    assert digest(Path('.local/scnet_models')/ENC/'model.safetensors')==WEIGHTS[0]
    cfg=Config(direct_k=48,seed_k=10,beta_semantic=.12,budget_bytes=16000,budget_tokens=2000,
               max_selected_nodes=40,evidence_layout='compact',encoder_id=SemanticEncoder.model_id,
               tokenizer_sha256=tokenizer_fingerprint(),embedding_digest=WEIGHTS[0])
    stamp=time.perf_counter()
    model,tok,info=load(ENC)
    write(RUN/'project'/'configuration.json',dict(encoder_load_seconds=time.perf_counter()-stamp,configuration=cfg.to_dict(),
          memory='One raw statement per note, metadata in groups of four, model links and compact hybrid scoring. No evaluation feedback or category leakage.',
          parse='Invalid JSON/schema or duplicate sources yield no generated metadata for that batch or no candidate links. No answers regenerated. Malformed answer JSON yields an empty answer. Citation errors are recorded separately.'))
    for ns in assigned('project'):
        dest=RUN/'project'/ns
        if (dest/'answers.json').is_file():
            continue
        start=time.perf_counter()
        if not (dest/'retrieval.json').exists():
            build(api,model,tok,info,ns,source[api.plan['cohort'][ns]['profile']],dest,cfg)
        def ask(case):
            r=case['retrieval']
            messages=[dict(role='system',content=SHORT_READER),
                      dict(role='user',content=r['context']+'\nQuestion: '+case['question'])]
            schema=dict(type='object',required=['answer','source_ids'],additionalProperties=False,
                   properties=dict(answer=dict(type='string'),source_ids=dict(type='array',
                   items=dict(type='string',enum=r['source_ids']))))
            row=api.call('project',ns,'answer',str(case['index']),messages,.7,4096,schema=schema)
            try:
                ans=json.loads(output(row))
                if not isinstance(ans['answer'],str):
                    raise ValueError('answer')
                case.update(prediction=ans['answer'],citations=ans.get('source_ids',[]))
                if not isinstance(case['citations'],list) or any(s not in r['source_ids'] for s in case['citations']):
                    case['invalid_citations']=True
            except (KeyError,ValueError,TypeError):
                case.update(prediction='',invalid_answer=True)
            return case
        with ThreadPoolExecutor(max_workers=10) as pool:
            answers=list(pool.map(ask,read(dest/'retrieval.json')))
        assert len(answers)==32
        write(dest/'answers.json',answers)
        snapshot('project',ns,stage='complete',n=len(answers),elapsed=time.perf_counter()-start)


if __name__=='__main__':
    run(Client())

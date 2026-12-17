"""Batch across independent conversations only, verify all requests through evaluate_dataset."""
from collections import Counter, defaultdict, deque
import contextlib
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace as Obj

from locomo4 import DATA, LLM, Generate, author, canonical, digest, load, now, read_json, stamp


class Capture(BaseException):
    """Escape the author's catch-and-default handlers before any state change."""


class InvalidReplay(BaseException):
    pass


class GuardedGenerate(Generate):
    """Fail a looping lane and let batch() retry it, without lowering the output budget."""
    def allowed(self,schema):
        normal=super().allowed(schema)
        starts={}
        def guard(i,seq):
            start=starts.setdefault(i,len(seq))
            generated=len(seq)-start
            if i in self.loops:
                return [self.eos[0]]
            if generated>=384 and generated%128==0:
                ids=seq[start:].tolist()
                # An evolution can legitimately copy up to five neighboring notes.
                # Reject only strong repetition in the response, never the prompt.
                grams=Counter(tuple(ids[j:j+32]) for j in range(len(ids)-31))
                if max(grams.values())>=8:
                    self.loops[i]=generated
                    return [self.eos[0]]
            return normal(i,seq)
        return guard

    def infer(self,*args,**kwargs):
        self.loops={}
        batch=super().infer(*args,**kwargs)
        for i,position in self.loops.items():
            row=batch['rows'][i]
            # The generator also calls prefix filters for already completed lanes.
            if row['output_tokens']>position:
                row.update(finish='repeated_32gram_8x',stop=None,output_tokens=position)
        return batch


def check(ok,reason):
    if not ok:
        raise InvalidReplay(reason)


def key(request):
    return sha256(canonical([request[k] for k in ('model','messages','response_format','temperature')]).encode()).hexdigest()


def reply(text):
    return Obj(choices=[Obj(message=Obj(content=text))])


class Recorder:
    def __init__(self,up,gen):
        self.up,self.gen=up,gen
        self.replay=defaultdict(list)

    def one(self,req,answer):
        self.replay[self.ns].append((key(req),answer))

    def capture(self,ns,invoke,previous=None):
        self.ns=ns
        early=deque([] if previous is None else [previous])
        def intercept(**req):
            if early:
                expected,value=early.popleft()
                check(req['messages']==expected,'different independent request')
                return reply(value)
            raise Capture(req)
        self.up.core.completion=intercept
        try:
            invoke()
        except Capture as signal:
            return signal.args[0]
        raise InvalidReplay('Upstream failed to request a completion')

    def submit(self,phase,tag,requests,strict=False):
        schema=requests[0]['response_format']['json_schema']['schema']
        temp=requests[0]['temperature']
        check(all(r['response_format']['json_schema']['schema']==schema and r['temperature']==temp
                  for r in requests),'mixed batch')
        return self.gen.batch('amem/'+phase,tag,[r['messages'] for r in requests],temp,schema,strict=strict)

    def save_turn(self,ns,agent,turn,evolution,text):
        self.ns=ns
        calls=[]
        def fill(**req):
            i=len(calls)
            if i==0:
                check(req['messages']==turn['messages'],'analysis request mismatch')
                value=turn['analysis']
            else:
                check(i==1 and key(req)==key(evolution),'evolution request mismatch')
                value=text
            calls.append(key(req))
            self.one(req,value)
            return reply(value)
        self.up.core.completion=fill
        agent.add_memory(turn['content'],time=turn['time'])
        check(len(calls)==2,'missing write request')


def evolve(out,up,gen,cohort):
    jobs=read_json(out/'amem/inputs.json')
    turns=defaultdict(list)
    for offset in range(0,len(jobs),32):
        batch=read_json(out/f'amem/analyze/{offset:04}.json')
        reqs=batch['attempts'][0]['rows']
        for j,req,value in zip(jobs[offset:offset+32],reqs,batch['results'],strict=True):
            check(req['messages']==j['messages'],'wrong analysis receipt')
            turns[j['ns']].append(dict(j,analysis=value))
    rec=Recorder(up,gen)
    agents={ns:up.api.advancedMemAgent('qwen3.5:4b','ollama',10,.5) for ns in turns}
    audit=Counter()
    start=time.perf_counter()
    for step in range(max(map(len,turns.values()))):
        active=[ns for ns in turns if len(turns[ns])>step]
        requests=[]
        for ns in active:
            j=turns[ns][step]
            call=lambda:agents[ns].add_memory(j['content'],time=j['time'])
            req=rec.capture(ns,call,(j['messages'],j['analysis']))
            check('should_evolve' in req['response_format']['json_schema']['schema']['required'],'not evolution')
            check(len(agents[ns].memory_system.memories)==step,'polluted prefix')
            requests.append(req)
        values=rec.submit('evolve',f'{step:04}',requests,strict=True)
        for ns,req,value in zip(active,requests,values,strict=True):
            rec.save_turn(ns,agents[ns],turns[ns][step],req,value)
            # The official code above has already applied its own parsing and fallbacks.
            # Diagnostic counters must never override a decision or trigger another call.
            try:
                decision=json.loads(value)
            except ValueError:
                decision={}
            audit['writes']+=1
            if isinstance(decision,dict) and decision.get('should_evolve'):
                audit['evolved']+=1
                audit.update(decision.get('actions') or [])
                if 'update_neighbor' in (decision.get('actions') or []):
                    audit['neighbor_length_mismatch']+=int(any(len(decision[k])!=min(step,5)
                        for k in ('new_context_neighborhood','new_tags_neighborhood')))
        stamp(out/'amem/progress.json',dict(time=now(),elapsed=time.perf_counter()-start,step=step+1,
              counts=audit,failures=dict(up.core.FAILURES),
              notes={n:len(a.memory_system.memories) for n,a in agents.items()}))
    check(audit['writes']==1557,'incomplete evolution')
    return agents,rec


def evaluate(out,cohort,up,gen,agents,rec):
    samples=up.loader.load_locomo_dataset(DATA)
    plan=[]
    for ns,info in cohort['cohorts'].items():
        sid=info['profile']
        for idx in info['indices']:
            q=samples[sid].qa[idx]
            def call(q=q,ns=ns,sid=sid,idx=idx):
                return agents[ns].answer_question(q.question,q.category,q.final_answer,random.Random(f'42:{sid}:{idx}'))
            plan.append(Obj(ns=ns,sid=sid,idx=idx,q=q,call=call,query=rec.capture(ns,call)))
    for i in range(0,len(plan),24):
        block=plan[i:i+24]
        vals=rec.submit('query',f'{i:03}',[x.query for x in block],strict=True)
        for row,v in zip(block,vals,strict=True):
            row.keywords=v
            row.answer=rec.capture(row.ns,row.call,(row.query['messages'],v))
    for i,row in enumerate(plan):
        row.text=rec.submit('answer',f'{i:03}',[row.answer],strict=True)[0]
        rec.ns=row.ns
        rec.one(row.query,row.keywords)
        rec.one(row.answer,row.text)
    # Independently re-run the unmodified evaluation, including original loader, memory, prompts and F1.
    expected=deque(pair for ns in agents for pair in rec.replay[ns])
    matched=[]
    def lookup(**request):
        check(bool(expected),'extra upstream request')
        k,value=expected.popleft()
        check(k==key(request),f'upstream mismatch at request {len(matched)}')
        matched.append(k)
        return reply(value)
    up.core.completion=lookup
    subsets={spec['profile']:set(spec['indices']) for spec in cohort['cohorts'].values()}
    chosen={}
    def selected(seq):
        if isinstance(seq[0],up.loader.LoCoMoSample):
            for i,s in enumerate(seq):
                if i in subsets:
                    chosen['sid']=i
                    yield i,s
        else:
            check(isinstance(seq[0],up.loader.QA),'unexpected enumeration')
            for i,q in enumerate(seq):
                if i in subsets[chosen['sid']]:
                    yield i,q
    up.api.enumerate=selected
    # Each verification needs a fresh upstream cache directory, even on restart.
    run=out/'amem'/('verification-'+str(time.time_ns()))
    run.mkdir()
    up.api.__file__=str(run/'test_advanced.py')
    ranked=[]
    search=up.core.SimpleEmbeddingRetriever.search
    def observed(self,query,k=5):
        ids=search(self,query,k)
        if k==10:
            ranked.append(dict(sid=chosen['sid'],query=query,ids=[int(i) for i in ids]))
        return ids
    up.core.SimpleEmbeddingRetriever.search=observed
    result=up.api.evaluate_dataset(str(DATA),'qwen3.5:4b',str(run/'upstream.json'),backend='ollama',
                                   retrieve_k=10,temperature_c5=.5,seed=42,legacy_c5_reference=False,refresh_index=False)
    stamp(run/'matched.json',matched)
    stamp(run/'ranked.json',ranked)
    check(len(matched)==3354 and not expected and len(ranked)==120,'incomplete verification')
    check(not result['cached_samples'],'unexpected cached samples')
    cases=result['individual_results']
    for row,x,r in zip(cases,plan,ranked,strict=True):
        try:
            expected_answer=json.loads(x.text)['answer']
        except (ValueError,KeyError,TypeError):
            expected_answer=x.text
        check(row['sample_id']==x.sid==r['sid'] and row['question']==x.q.question and
              row['prediction']==expected_answer,'upstream QA mismatch')
        row.update(ns=x.ns,index=x.idx,ranked=r,answer_messages=x.answer['messages'],keywords=x.keywords)
    stamp(out/'amem/scores.json',dict(questions=cases,recorded=now(),upstream=run.name,
        verified_requests=len(matched),failures=result['llm_failures'],answer_parse_errors=result['answer_parse_errors']))


def run(out):
    plan=read_json(out/'protocol.json')
    cohort=plan['cohort']
    check(digest(DATA)==cohort['source_sha256'] and
          all(digest(out/'sources'/f)==v for f,v in cohort['files'].items()),'upstream inputs changed')
    model,tok,info=load(LLM)
    check(info==plan['model'],'reader mismatch')
    gen=GuardedGenerate(model,tok,out)
    up=author(out,cohort)
    with (out/'amem/upstream.log').open('a',encoding='utf8') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        agents,rec=evolve(out,up,gen,cohort)
        evaluate(out,cohort,up,gen,agents,rec)
    print(now(),'Verified 120 questions through evaluate_dataset')


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())

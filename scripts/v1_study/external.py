"""Agent-memory adaptation with a shared reader and authoritative state, not LoCoMo QA."""
from pathlib import Path
from time import perf_counter
from collections import Counter,defaultdict
import sys
from .common import RUN,ROOT,CORE,save,receipt,read,now,sha,prepare_jobs,key,verify_reader
from . import recall,diary,embedding,native
from .measures import grade,summarize,paired,records
from .freeze import verify
from .challenge import TEST
from associative_memory.v1.engine import AgentMemory
from associative_memory.v1.request import Request
from scripts.return_study.grade import parse


def build():
    t=perf_counter()
    cfg=verify()
    assert cfg['external']==list(recall.ARMS)
    root=RUN/'matched'
    source=RUN/TEST
    cases=read(source/'prefixes.json')
    raw=read(RUN/'lightmem/diaries.json')
    assert raw==[diary.display(c) for c in cases]==read(RUN/'lightmem-covered/diaries.json')
    retrieved={}
    for arm,folder in [('original','lightmem'),('covered','lightmem-covered')]:
        p=RUN/folder
        assert sha(p/'found.json')==read(p/'audit.json')['outputs']
        retrieved[arm]=read(p/'found.json')
    front,_=native.assignments(TEST)
    encoder=embedding.load(TEST)
    jobs,links,options,metadata=[],[],{},[]
    for c in cases:
        history,_=native.read_history(c,front)
        with AgentMemory(':memory:',c['id'],similarity=encoder) as agent:
            agent.record_batch(history)
            for q in c['queries']:
                qid=q['id']
                assert qid not in options
                choice=recall.options(c,q)
                options[qid]=choice
                snap=agent.snapshot(q['project'],before=q['time'])
                raw_cards=recall.scored_evidence(c,snap,q,encoder)
                plain=recall.light_rows(retrieved['original'],q)
                covered=recall.light_rows(retrieved['covered'],q)
                groups=dict(**raw_cards,lightmem=plain,lightmem_covered=covered,lightmem_60=plain,covered_60=covered,
                      full_journal=[dict(id=','.join(row['ids']),text=row['stamp'][:10]+' '+row['content'])
                                    for row in diary.history(c)])
                assert sorted(groups)==sorted(recall.ARMS)
                for method in recall.ARMS:
                    limited=method not in ('lightmem_60','covered_60','full_journal')
                    packed=recall.pack(groups[method],bounded=limited)
                    if limited:
                        assert packed['n']<=recall.K and packed['evidence_tokens']<=recall.BUDGET
                    user=recall.question(c,q,packed,choice)
                    job=key('matched',method,qid)
                    jobs.append(dict(key=job,user=user))
                    links.append(dict(job=job,key=qid,case=c['id'],method=method))
                    metadata.append(dict(job=job,method=method,available=len(groups[method]),
                             evidence=packed['ids'],used=packed['n'],omitted_for_length=packed['skipped'],
                             tokens=packed['evidence_tokens']))
    assert len(options)==600 and len(jobs)==len(recall.ARMS)*600
    save(root/'options.json',options)
    save(root/'packing.json',metadata)
    prepare_jobs(root,recall.SYSTEM,jobs,links,481705,dict(questions=600,arms=list(recall.ARMS),
        main=sha(RUN/'protocol.json'),source=sha(source/'prefixes.json'),options=sha(root/'options.json'),
        packing=sha(root/'packing.json'),elapsed=perf_counter()-t,
        ranking='Prompt options fixed per query across methods. Response must be exactly one JSON field pick. '
                 'Q is a deliberate question. Invalid, unfinished, unavailable role or unsupported ID is a miss. '
                 'Endpoint uses identical 4B reader, intent parse, parameter parser and deterministic task status. '
                 'Only memory evidence changes. Raw journal and native combined top 60 are separate budget controls.'),
        sources=(Path(__file__),Path(recall.__file__),Path(native.__file__)))


def answer(raw,options):
    obj=parse(raw['output'])
    if (raw['finish']!='eos' or not obj or set(obj)!={'pick'} or not isinstance(obj['pick'],str)
            or obj['pick'] not in options):
        return None
    return options[obj['pick']]


def score():
    t=perf_counter()
    verify()
    folder=RUN/'matched'
    responses,cost=verify_reader(folder)
    protocol=read(folder/'setup.json')['protocol']
    assert sha(folder/'options.json')==protocol['options'] and sha(folder/'packing.json')==protocol['packing']
    table=read(folder/'options.json')
    packing={row['job']:row for row in read(folder/'packing.json')}
    index={(r['key'],r['method']):r['job'] for r in read(folder/'evidence.json')}
    cases,truth=records(TEST)
    front,_=native.assignments(TEST)
    assert len(index)==len(packing)==len(responses)
    counts=defaultdict(Counter)
    details=[]
    for c,label in zip(cases,truth,strict=True):
        history,_=native.read_history(c,front)
        refs={z['id']:z for z in label['questions']}
        with AgentMemory(':memory:',c['id']) as agent:
            assert agent.record_batch(history)==len(history)
            for q in c['queries']:
                qid=q['id']
                request=native.parse_request(c,q,front)
                y=refs[qid]
                assert table[qid]==recall.options(c,q)
                scores,decisions={},{}
                for arm in recall.ARMS:
                    job=index[qid,arm]
                    raw=responses[job]
                    packed=packing[job]
                    choice=answer(raw,table[qid])
                    invalid=choice is None
                    proposal=None if invalid else agent.resolve_choice(request,**choice)
                    score=grade(proposal,y,invalid=invalid,memory_choice=choice)
                    # Rejection of a wrong candidate is not credit for choosing to ask.
                    if score['correct'] and not score['exact_memory']:
                        score.update(correct=0,wrong=1,cost=5)
                    if request['intent'].reason in ('invalid','unfinished'):
                        score.update(correct=0,wrong=1,extra=0,cost=5)
                    scores[arm]=score
                    decisions[arm]=dict(job=job,choice=choice,plan=proposal.plan if proposal else None)
                    counts[arm].update(input_tokens=raw['input_tokens'],output_tokens=raw['output_tokens'],
                        cap=int(raw['finish']=='length'),calls=1,evidence=packed['tokens'],items=packed['used'],
                        omitted=packed['omitted_for_length'],invalid=int(invalid),explicit_asks=int(not invalid and choice['task'] is None))
                details.append(dict(id=qid,case=c['id'],language=c['lang'],cluster=label['cluster'],world=label['world'],
                  section=label['distribution'],kind=y['kind'],days=y['days'],intent=y['intent'],scores=scores,
                  decisions=decisions))
    save(folder/'details.json',details)
    panels=summarize(details,recall.ARMS)
    for portion in ('regular','irregular'):
        panels['distribution/'+portion]=summarize([r for r in details if r['section']==portion],recall.ARMS)['all']
    effect={}
    for a,b in [('v1_evidence',k) for k in recall.ARMS if k!='v1_evidence']+[
                ('lightmem_covered','lightmem'),('covered_60','lightmem_60')]:
        effect[a+'-'+b]={k:paired(details,a,b,k) for k in ('exact_memory','correct','cost')}
    receipt(folder/'report.json',dict(panels=panels,effects=effect,cost=cost,arms=counts,
            output=sha(folder/'details.json'),done=now(),seconds=perf_counter()-t,
            script=sha(Path(__file__)),main=sha(RUN/'protocol.json')))
    for arm in recall.ARMS:
        m=panels['all']['methods'][arm]
        print(arm,m['exact_memory'],m['correct'],m['wrong'],m['extra'],m['invalid'],counts[arm]['input_tokens'])


if __name__=='__main__':
    assert __debug__
    (build if '--build' in sys.argv else score)()

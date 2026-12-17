"""Archive the calibration diagnostic before the sustained-shift feature is added."""
from time import perf_counter
from .common import RUN,now,save,sha,files,CORE
from .measures import records,grade,summarize
from .embedding import load
from associative_memory.v1.engine import AgentMemory
from associative_memory.v1.ranking import POLICIES


def run():
    t=perf_counter()
    data,labels=records('calibration')
    encoder=load('calibration')
    rows=[]
    for case,g in zip(data,labels,strict=True):
        with AgentMemory(':memory:',case['id'],similarity=encoder) as agent:
            agent.record_batch(case['events'])
            refs={r['id']:r for r in g['questions']}
            for q in case['queries']:
                ref=refs[q['id']]
                request={k:v for k,v in q.items() if k!='id'}
                request['intent']=ref['intent']
                scores=agent.compare(request,policies=POLICIES)
                rows.append(dict(id=q['id'],cluster=g['cluster'],kind=ref['kind'],days=ref['days'],
                            language=case['lang'],intent=ref['intent'],scores={k:grade(v,ref) for k,v in scores.items()},
                            choices={k:v.plan for k,v in scores.items()}))
    folder=RUN/'calibration'
    save(folder/'initial.json',rows)
    save(folder/'initial-report.json',dict(done=now(),seconds=perf_counter()-t,results=summarize(rows,POLICIES),
                  output=sha(folder/'initial.json'),code=files(CORE.glob('*.py')),
                  role='Development only. Typed intent and instructions. Initial ambiguity barrier had '
                    'suppressed unrelated views on the older sandbox; narrowed it to the originating page.'))
    for f in CORE.glob('*.py'):
        dest=folder/'prior'/f.name
        dest.parent.mkdir(exist_ok=True)
        with dest.open('xb') as out:
            out.write(f.read_bytes())


if __name__=='__main__':
    run()

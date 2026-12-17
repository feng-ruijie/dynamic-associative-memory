"""Use previously unscored workspace pairs. Preserve isolation from all model fitting."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import json
from scripts.session_return import corpus as c
from scripts.return_study.paths import ROOT, RUN as OLD, BASE, PREVIOUS, read, sha, save, now
from scripts.return_study.split import assign,token

RUN = ROOT/'runs/return-availability-20261215'
RUN.mkdir(exist_ok=True)


def exclude():
    used, forbidden_u, forbidden_r = set(),set(),set()
    for k,p in enumerate([PREVIOUS/'dev.evaluation.json',PREVIOUS/'hold.evaluation.json',
                          BASE/'reserve/hold.evaluation.json']):
        for row in read(p):
            u,r = row['user'],row['repo']
            used.add((u,r))
            if k==0:
                forbidden_u.add(u)
                forbidden_r.add(r)
    for part in ('train','validation','test'):
        with (OLD/(part+'.jsonl')).open(encoding='utf8') as f:
            for line in f:
                row = json.loads(line)
                u,r = row['user'],row['repo']
                used.add((u,r))
                if part!='test':
                    forbidden_u.add(u)
                    forbidden_r.add(r)
    return used,forbidden_u,forbidden_r


def extract():
    started = perf_counter()
    used,block_actor,block_repo = exclude()
    users = {u for u,_ in used}
    repos = {r for _,r in used}
    groups = defaultdict(list)
    for path in c.checked():
        for batch in c.pq.ParquetFile(path).iter_batches(columns=['user.id','user.type','workflow_run.repository.full_name',
                      'task.id','created_at','completed_at','event.type','session_index','prompt']):
            field = c.pc.struct_field
            columns = [field(batch['user'],'id'),field(batch['user'],'type'),
                       field(field(batch['workflow_run'],'repository'),'full_name'),field(batch['task'],'id'),
                       c.pc.cast(batch['created_at'],'int64'),c.pc.cast(batch['completed_at'],'int64'),
                       field(batch['event'],'type'),batch['session_index'],batch['prompt']]
            for actor,kind,project,task,ts,end,channel,offset,prompt in zip(*(v.to_pylist() for v in columns),strict=True):
                if not (kind=='user' and actor and task and project and ts):
                    continue
                u,r = c.opaque('actor',actor),c.opaque('repository',project.casefold())
                if (u,r) in used or u in block_actor or r in block_repo:
                    continue
                groups[u,r].append((ts,int(offset),c.opaque('task',task),channel or 'unknown',
                                    tuple(token(w) for w in c.terms(prompt or '')),end))
    # Inclusion depends on observable choice opportunity, never on eventual continuation.
    def exposed(items):
        seen = set()
        history = []
        for time,offset,t,ch,words,end in sorted(items,key=lambda r:r[0]):
            if len({a for start,a in history[-128:] if 0<time-start<=30*c.DAY})>=2:
                return True
            history.append((time,t))
        return False
    groups = {key:items for key,items in groups.items() if len(items)>=3 and exposed(items)}
    components = assign(groups)
    source = RUN/'field.jsonl'
    with source.open('x',encoding='utf8',newline='\n') as out:
        for (u,r),items in sorted(groups.items()):
            assert (u,r) not in used and u not in block_actor and r not in block_repo
            origin = min(v[0] for v in items)
            events = [[ts-origin,i,t,ch,k,end-origin if end and end>=ts else None] for ts,i,t,ch,k,end in items]
            row = dict(user=u,repo=r,cluster=components[u,r][1],history=events)
            out.write(json.dumps(row,separators=(',',':'))+'\n')
    meta = dict(workspaces=len(groups),source=sha(source),release=c.REV,seconds=perf_counter()-started,done=now(),
        actors=len({u for u,_ in groups}),repos=len({r for _,r in groups}),
        components=len({v[1] for v in components.values()}),joint_overlap=len(set(groups)&used),
        prior_eval_actors=len({u for u,_ in groups}&users),prior_eval_repos=len({r for _,r in groups}&repos),
        exclusion='No workspace pair previously scored. Neither actor nor repository used for development, '
                  'including earlier text train and all availability calibration. Overlap with other evaluated '
                  'actors or repositories outside these pairs is possible. Independent histories per workspace.',
        script=sha(Path(__file__)))
    save(RUN/'field.json',meta)
    print(meta,flush=True)


def blocks(part):
    if part=='field':
        source = RUN/'field.jsonl'
        assert sha(source)==read(RUN/'field.json')['source']
        with source.open(encoding='utf8') as f:
            for line in f:
                yield json.loads(line)
    else:
        assert part=='validation'
        assert sha(OLD/'validation.jsonl')==read(OLD/'split.json')['groups'][part]['sha256']
        assert sha(OLD/'validation.receipts.jsonl')==read(OLD/'receipts.json')['groups'][part]['sha256']
        with (OLD/'validation.jsonl').open() as f,(OLD/'validation.receipts.jsonl').open() as ends:
            for line,ack in zip(f,ends,strict=True):
                obj = json.loads(line)
                obj['history'] = [[*r,t] for r,t in zip(obj['history'],json.loads(ack),strict=True)]
                yield obj


if __name__=='__main__':
    extract()

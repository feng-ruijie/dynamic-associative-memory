"""Create an offline task-return forecast benchmark from the AgentLogs session table.

Only historical session identities, channel, timestamp and hashes of redacted
query terms are retained. Do not ingest agent execution logs, replies, results,
PR numbers, branch names, future task metadata, file contents or tool commands.
"""
from collections import defaultdict, Counter
from datetime import datetime
from itertools import groupby
from pathlib import Path
from time import perf_counter
import json,hashlib,re,unicodedata,sys
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/agent-session-return-20261215'
CACHE=ROOT/'.local/datasets/agentlogs-20261008'
REV='25549ec57745fdf174620c1e75d7fd02d9c4dc22'
DAY=86400000
SEED='agent-return-v1'
POLICY=dict(lookback_days=30,max_tasks=10,max_history=128,max_terms=96,short_words=10,seed=SEED,
    split='Hold out repositories (SHA-256, three of four buckets). Omit from development any actor '
          'also present in holdout. Group by actor and repository; do not pool memories across workspaces.',
    source='Session metadata only, workflow-run repository, numeric actor of type user, nonempty prompt. '
           'This restricts the observed population. Some may be programmatic; include an API-event breakdown.',
    primary='Last eligible return per actor and repository. Predict the historical task ID before observing '
            'the current session. Closed set: at least two recent tasks including the target. All other eligible '
            'sessions also scored as a rolling secondary check. Same timestamp events are never cues for each other.',
    visibility='History includes only prior user requests. The current request supplies redacted terms and event '
               'channel, not the task, group position, PR, issue, URL, branch, response or interval until completion. '
               'No history is removed for duplicating a prompt. The final eligible marker is only used by scoring.')


def now():
    return datetime.now().astimezone().isoformat()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,data):
    if p.exists():
        assert read(p)==data,p
        return
    with p.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def opaque(namespace,x):
    return hashlib.sha256((SEED+'/'+namespace+'/'+str(x)).encode()).hexdigest()[:24]


def terms(message):
    text=unicodedata.normalize('NFKC',message).casefold()
    text=re.sub(r'https?://\S+|@\S+|#\d+|\b[0-9a-f]{7,}\b|\b[^\s@]+@[^\s@]+\b|[0-9]+',' ',text)
    return re.findall(r'[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+',text)[:POLICY['max_terms']]


def checked():
    meta=read(RUN/'release.json')
    assert meta['sha']==REV and meta['repo']=='risenlab/agentlogs'
    for record in sorted(meta['files'],key=lambda r:r['rfilename']):
        path=CACHE/Path(record['rfilename']).name
        assert sha(path)==record['lfs']['sha256']
        yield path


def records():
    columns=['session_index','task.id','user.type','user.id','workflow_run.repository.full_name',
             'created_at','event.type','prompt']
    for p in checked():
        file=pq.ParquetFile(p)
        for batch in file.iter_batches(columns=columns,batch_size=8192):
            field=lambda name,k:pc.struct_field(batch[name],k)
            vectors=[batch['session_index'],field('task','id'),field('user','type'),field('user','id'),
                     pc.struct_field(field('workflow_run','repository'),'full_name'),
                     pc.cast(batch['created_at'],'int64'),field('event','type'),batch['prompt']]
            yield from zip(*(v.to_pylist() for v in vectors), strict=True)


def examples(group):
    history=[]
    for tick,simultaneous in groupby(sorted(group,key=lambda z:z[0]),key=lambda z:z[0]):
        batch=list(simultaneous)
        history=[r for r in history[-POLICY['max_history']:] if tick-r[0]<=POLICY['lookback_days']*DAY]
        roster=list(dict.fromkeys(r[2] for r in reversed(history)))[:POLICY['max_tasks']]
        if len(roster)>1:
            eligible=[e for e in history if e[2] in roster]
            for _,idx,task,channel,words in batch:
                if idx>0 and task in roster:
                    yield (tick,task,channel,words,roster,eligible)
        history.extend(batch)


def extract():
    start=perf_counter()
    sessions=Counter()
    grouped=defaultdict(list)
    cache={}
    def token(t):
        if t not in cache:
            cache[t]=int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8,person=b'cue-study').digest(),'big')
        return cache[t]
    for i,task,kind,user,repo,ts,channel,msg in records():
        sessions['all']+=1
        if not (user and repo and task and ts and msg and kind=='user'):
            continue
        sessions['metadata']+=1
        words=terms(msg)
        if not words:
            sessions['empty_after_mask']+=1
            continue
        group=opaque('repository',repo.casefold()),opaque('actor',user)
        grouped[group].append((ts,int(i),opaque('task',task),channel or 'unknown',tuple(token(w) for w in words)))
    hold_users={u for r,u in grouped if int(r,16)%4!=0}
    reports={}
    for mode in ('dev','hold'):
        metrics=Counter()
        repos=set()
        who=set()
        historyfile=RUN/(mode+'.history.jsonl')
        with historyfile.open('x',encoding='utf8') as stream:
            for (repo,user),items in sorted(grouped.items()):
                if (mode=='dev')!=(int(repo,16)%4==0):
                    continue
                if mode=='dev' and user in hold_users:
                    metrics['excluded_cross_actor_groups']+=1
                    continue
                counts=Counter()
                for t,focus,channel,words,roster,history in examples(items):
                    prev=[r for r in history if r[2]==focus]
                    counts['n']+=1
                    counts['is_switch']+=int(focus!=roster[0])
                    counts['short']+=int(len(words)<=10)
                    counts['after_day']+=int(t-prev[-1][0]>=DAY)
                    counts['after_week']+=int(t-prev[-1][0]>=7*DAY)
                    counts['no_exact']+=int(not any(words==r[4] for r in history))
                if not counts:
                    continue
                assert min(r[0] for r in items)>0
                repos.add(repo);who.add(user)
                metrics['workspaces']+=1
                metrics.update(counts)
                # Pseudonymous data for local evaluation only. Relative time, no wall-clock labels.
                origin=min(z[0] for z in items)
                stream.write(json.dumps(dict(repo=repo,actor=user,
                    history=[[x[0]-origin,*x[1:]] for x in items]),separators=(',',':'))+'\n')
        reports[mode]=dict(counts=dict(metrics),actors=len(who),repos=len(repos),sha256=sha(historyfile))
        print(mode,reports[mode],flush=True)
    meta=dict(recorded=now(),source=REV,seconds=perf_counter()-start,policy=POLICY,
              records=dict(sessions),groups=reports,script=sha(Path(__file__)),pyarrow=pa.__version__)
    save(RUN/'split.json',meta)


if __name__=='__main__':
    extract()

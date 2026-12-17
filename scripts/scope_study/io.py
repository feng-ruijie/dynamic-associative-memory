"""Immutable receipts and independent jobs: only opaque request keys and text leave the scorer."""
from pathlib import Path
from time import perf_counter
from random import Random
import json
from hashlib import sha256
from scripts.return_study.paths import ROOT, EXP, now, sha, save, read, receipt
from scripts.return_study.seal import seal

RUN = ROOT/'runs/association-scope-20261215'
RUN.mkdir(exist_ok=True)

BASE = """你为项目维护记忆。候选编号和界面由系统提供，日序从1开始。只按要求输出严格JSON，不输出推理过程。"""
RULES = """专门指定页面的约定优先于项目约定。明确固定的设置持续有效。限期安排从指定当天算起，包含当天，到期恢复原来的约定。临时试验不能覆盖长期偏好。撤销只清除指定范围。仅在没有有效约定时才参考历史采纳，优先看同一页面反复采纳的任务，同一天相同选择的重试只计一次。请求含义不明或缺乏可靠的上下文时应追问。"""
WRITE = """判断这条用户话语是否改变未来的默认选择。候选已由客户端记录。只给出 {"op":"操作","scope":"范围","days":天数}。操作可取 set 明确长期设定、window 有连续日数限制、once 仅本次、clear 撤销约定、ignore 只提到或否定而没有要求改变、unclear 想换但范围或期限不明确。范围取 page 仅当前页面或 project 整个项目。once、ignore、unclear 的范围填 none。days 仅在 window 填正整数，其余一律填0。"""
PLAN = """根据给定历史判断这次最应接续哪项任务，不能执行。返回 {"task":"候选编号"}。需要澄清时返回 {"task":null}。"""


def key(*fields):
    return sha256(json.dumps(fields,ensure_ascii=False).encode()).hexdigest()[:22]


def describe(event):
    label = event.get('target') or '无'
    return f"第{event['day']}日 {event['view']}，{label}，"+(event['text'] or '已确认的日常操作')


def render(case, history):
    q = case['query']
    return PLAN+RULES+'\n候选 '+json.dumps(case['cards'],ensure_ascii=False)+'\n历史从早到晚\n'+ \
        '\n'.join(describe(e) for e in history)+f"\n第{q['day']}日 在{q['view']}说：{q['text']}"


def write_jobs(cases,labels,dest,seed,*,writer=WRITE,plan=render,script,protocol):
    assert len(cases)==len(labels)
    work = []
    index = []
    start = perf_counter()
    def job(item,kind,body,event=None):
        jobid = key('job',item['id'],kind,event)
        work.append(dict(key=jobid,user=body))
        index.append(dict(key=item['id'],method=kind,event=event,job=jobid))
    for item,truth in zip(cases,labels,strict=True):
        assert item['id']==truth['id']
        h = item['history']
        assert all(e['day'] < item['query']['day'] for e in h)
        for e in h:
            if e['text']:
                job(item,'write',writer+'\n'+describe(e),e['id'])
        job(item,'full',plan(item,h))
        job(item,'recent',plan(item,h[-6:]))
    assert len(work)==len({j['key'] for j in work})
    Random(seed+501).shuffle(work)
    dest.mkdir(exist_ok=True)
    docs = {'input.json':cases,'labels.json':labels,'jobs.json':dict(system=BASE,tasks=work),'evidence.json':index}
    for name,data in docs.items():
        save(dest/name,data)
    save(dest/'setup.json',dict(done=now(),seconds=perf_counter()-start,seed=seed,questions=len(cases),
        calls=len(work),code=sha(Path(script)),formatter=sha(Path(__file__)),protocol=protocol,
        hashes={k:sha(dest/k) for k in docs}))
    print(dest.name,len(cases),len(work),flush=True)
    seal(dest,batch=12)

"""Lossless English/Chinese display of the typed history, shared by all memory baselines."""
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from .common import DAY,RUN,save,read,sha,encode,now,files,SRC,ROOT
import hashlib

def date(t):
    return datetime.fromtimestamp(t/1000,timezone.utc).strftime('%Y-%m-%d')


def record(e,zh=False):
    op=e['kind']
    t=e.get('task','')
    if op=='register':
        caption=f"{t} {e['title']} {e['tool']} {encode(e['config'])}"
        return ('登记任务 ' if zh else 'I registered ')+caption+(' + '+','.join(e['roles']) if e['roles'] else '')
    if op=='resource':
        return e['role']+' '+e['ref']+'='+e['value']
    if op=='choice':
        tag=('仅本次' if zh else 'once') if e.get('once') else ('已采纳' if zh else 'accepted')
        return f"{tag} {e['view']} [{e['context']}] → {t}"
    if op=='link':
        return e['source']+' → '+e['destination']
    if op=='scope':
        return f"{e['view']} {t} "+e['text']
    if op=='run':
        terms=[t,e['status'],e['run_id']]
        if e.get('once'):
            terms.extend(['仅本次' if zh else 'once',encode(e.get('override',{}))])
        if e.get('error'):
            terms.append(e['error'])
        return ' '.join(terms)
    if op in ('repair','set_default'):
        return ' '.join([t,op,e.get('run_id',''),encode(e['patch'])])
    raise ValueError(op)


def history(case):
    groups=defaultdict(list)
    for e in case['events']:
        groups[e['time']//DAY].append(e)
    zh=case['lang']=='zh'
    result=[]
    for _,group in sorted(groups.items()):
        body=[]
        batch=[]
        def flush():
            if batch:
                body.append(('我确认的配套关系（逐项独立）' if zh else 'I confirmed the following independent pairings: ')+
                            ', '.join(batch))
                batch.clear()
        accepted=[]
        def uses():
            if accepted:
                body.append(('我实际采用的任务（页面 [标签] → 任务）' if zh else 'I used these tasks (page [tag] → task): ')+
                       ', '.join(accepted))
                accepted.clear()
        for e in group:
            if e['kind']=='choice' and not e.get('once'):
                flush()
                accepted.append(f"{e['view']} [{e['context']}] → {e['task']}")
            elif e['kind']=='link':
                uses()
                batch.append(record(e,zh))
            else:
                uses()
                flush()
                body.append(record(e,zh))
        uses()
        flush()
        result.append(dict(stamp=date(group[0]['time'])+' 09:00:00',ids=[e['id'] for e in group],
                 content=('我的项目记录。' if zh else 'My project journal. ')+('。' if zh else '. ').join(body)))
    assert [e for r in result for e in r['ids']]==[e['id'] for e in case['events']]
    return result


def query_text(case,q):
    zh=case['lang']=='zh'
    if zh:
        suffix='要用哪个脚本、数据源和预设？' if q['task'] else '要接续哪项任务？'
        return f"{date(q['time'])}，页面 {q['view']}，标签 {q['context']}。{q['text']} {suffix}"
    suffix='Which script, source and preset should I use?' if q['task'] else 'Which task should I resume?'
    return f"{date(q['time'])} Page {q['view']}, tag {q['context']}. {q['text']} {suffix}"


def display(case):
    return dict(id=case['id'],history=history(case),questions=[
                dict(id=q['id'],text=query_text(case,q)) for q in case['queries']])


def prepare_light(stage,part,start=0,limit=None):
    t=perf_counter()
    cohort=RUN/stage
    folder=RUN/part
    cases=read(cohort/'prefixes.json')[start:limit]
    docs=[display(c) for c in cases]
    assert len(docs) and all(len(v['questions'])==6 for v in docs)
    save(folder/'diaries.json',docs)
    src=ROOT/'.local/baselines/lightmem-upstream'
    hooks=ROOT/'runs/locomo-4b-official-20261212/sources/light_transport.py'
    support=[SRC/f for f in ['lm_probe.py','light.py','batch.py']]
    protocol=dict(name='LightMem project diary adaptation',rev='80211869f55e9c2276a7e7f564356d6cb03b7d8c',
        source=sha(cohort/'prefixes.json'),input=sha(folder/'diaries.json'),n=len(docs),questions=6*len(docs),
        official={p.relative_to(src).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                   for p in [src/'experiments/locomo'/k for k in
            ('add_locomo.py','prompts.py','retrievers.py','search_locomo.py')]+[src/'src/lightmem'/k for k in
             ('memory/lightmem.py','memory/utils.py','factory/memory_manager/transformers.py','factory/memory_manager/openai.py')]},
        bridge=sha(hooks),scripts={p.name:sha(p) for p in support},converter=sha(Path(__file__)),
        config=dict(compression=.6,topic_segment=True,extraction='flat',summary=False,update='offline',
             threshold=.9,embedding='all-MiniLM-L6-v2',top=60,attention='eager',model='Qwen3.5-4B',
             dtype='bfloat16',writer_limit=16000,context=32768,extract_batch=12,update_batch=16),
        notice='One chronological journal entry per activity day. All earlier observations, no query outcomes. '
           'LoCoMo flat prompts and offline updates. Local BF16 transport. Native parse, conversion and Qdrant. '
           'Batch only independent calls, keyed replay. Save raw outputs before parsing. No repair or retry of returned content. '
           'The question and answer adapter is shared with the other evidence systems, not official LoCoMo scoring.',
        registered=now(),seconds=perf_counter()-t)
    save(folder/'light.lock.json',protocol)
    print(part,len(docs),sha(folder/'light.lock.json'))

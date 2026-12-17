"""Blind simulation of a persisted project: user scope plus confirmed co-use and task state."""
from random import Random
from pathlib import Path
from time import perf_counter
import json
from associative_memory import scoped_planner as sp, directive_ledger as dl, scope_memory as sm
from .io import RUN,ROOT,BASE,key,save,read,sha,now,seal
from scripts.return_study.paths import DAY

OUT=RUN/'workspace'
SEED=83643012
DOMAINS=('校刊合成','展柜盘点','茶园水量','设备巡查','社团签到','海报打样','音乐采样','配音校验',
         '书目去错','船期统计','手稿录入','温室照明','棋谱验证','检索评测','广告字幕','行程规划')
KINDS=('regional','window','older','cancel','unclear','clarified','usage','no_history','reset',
       'nested','announcement','unrelated')
TEXTS={
 'G': ('以后就按这个处理，覆盖项目下的全部页面。','给所有窗口都定下这项，以后没特别交代就用它。','在这个项目里，把它存为往后的通用方案。'),
 'L': ('我在这个页面工作时，往后都从它开始，别的页面别动。','当前这张卡片以后留个专属选择，就是它。','下次回到这一页，仍然优先这个，作为固定选项。'),
 'C': ('把这个窗口原有的个人设置撤掉，让它回到项目通用值。','这一页单独设的那条不用了，照项目里通常的来。','作废眼前这个页面的专用设置。'),
 'R': ('把本项目的统一默认清掉，此后不再有全局偏好。','在项目这一级取消原本通用的选择。','不再沿用本项目统一的那项，移除它。'),
 'U': ('先转过去吧，持续多久我没想清，过阵子再说。','我要改常用项，但还没想好仅这页用还是整个项目都用。','准备换它一阵，到什么时候再换回来还不确定。'),
 'N': ('我只想看它这一回的对照结果，之后照旧。','别听同事说的“以后全项目都改用它”，保持原状。','这个选项只是拿来举例，之前怎么定的还怎么做。')}

def phrase(code,seed):
    rng=Random(seed)
    if code in TEXTS:
        return rng.choice(TEXTS[code])
    loc='本项目里的每个页面' if code[0]=='G' else '仅手头这一页'
    days=int(code[1:])
    duration='一个星期' if days==7 and rng.random()<.5 else f'{days} 天'
    return rng.choice([f'从今天算，{loc}连续采用它{duration}，到时还原。',f'{loc}的这次变更只管{duration}，头一天算今天。'])


def scenario(seed,domain,kind,world):
    rng=Random(seed)
    left,right,third=rng.sample(['校对页','准备区','预览卡','验收面板','跟踪表','备选页'],3)
    ids=rng.sample([f'T{j}' for j in range(11,91)],4)
    a,b,c,d=ids
    events=[]
    def add(day,task,op,**fields):
        events.append(dict(id='e'+str(len(events)),time=day*DAY+len(events)*60000,
                           task=task,kind=op,project=domain,**fields))
    for t in ids:
        add(0,t,'register',tool='prepare',config=dict(suite='q'+str(rng.randrange(100,900)),workers=8,model='4B'))
    # Only the binding changes in the usage pair. Time, task frequencies and task order are held fixed.
    visits=[]
    for day in range(1,8):
        order=[a,c]
        rng.shuffle(order)
        for task in order:
            page=left if ((task==a)^bool(kind=='usage' and world)) else right
            add(day,task,'run',view=page,accepted=True,status='ok',run_id='act'+str(len(events)))
            visits.append([day,page,task])
    directives=[(9,left,b,'G'),(11,left,c,'L'),(12,right,d,'N'),(14,left,a,'N')]
    locations=[left,left]
    if kind=='regional':
        directives[-1]=(14,right,d,'G' if world else 'L')
        locations=[left,third]
        expected=[c,d if world else b]
    elif kind=='window':
        directives[-1]=(14,left,a,'L7' if world else 'L12')
        expected=[a,c if world else a]
    elif kind=='older':
        directives[1]=(11,right,c,'G')
        directives[-1]=(14,left,d,'G7' if world else 'G14')
        expected=[d,c if world else d]
    elif kind=='cancel':
        directives[-1]=(14,left,d,'C' if world else 'N')
        expected=[b,b] if world else [c,c]
    elif kind=='unclear':
        directives[-1]=(14,left,a,'U' if world else 'N')
        expected=[None,None] if world else [c,c]
    elif kind=='clarified':
        directives[2]=(12,left,c,'U')
        directives[-1]=(14,left,a,'L' if world else 'N')
        expected=[a,a] if world else [None,None]
    elif kind in ('usage','no_history'):
        directives=[(9,right,b,'N'),(11,right,c,'N'),(12,left,c,'N'),(14,left,b,'N')]
        if kind=='usage':
            locations=[left,right]
            expected=[c,a] if world else [a,c]
        else:
            directives[-1]=(14,left,b,'G' if world else 'N')
            locations=[third,third]
            expected=[b,b] if world else [None,None]
    elif kind=='reset':
        directives[-1]=(14,right,d,'R' if world else 'N')
        locations=[right,right]
        expected=[c,c] if world else [b,b]
    elif kind=='nested':
        directives[2]=(12,left,b,'L14')
        directives[-1]=(14,left,d,'L7' if world else 'L12')
        expected=[d,b if world else d]
    elif kind=='announcement':
        directives[-1]=(14,left,a,'L' if world else 'N')
        expected=[a,a] if world else [c,c]
    else:
        directives[1]=(11,left,c,'N')
        directives[2]=(12,left,a,'L14')
        directives[-1]=(14,right,d,'G' if world else 'N')
        locations=[left,right]
        expected=[a,d if world else b]
    updates=[]
    for j,(day,page,t,code) in enumerate(directives):
        updates.append(dict(id='abcd'[j],view=page,target=t,day=day,text=phrase(code,seed+961*j)))
    cards={}
    for j,task in enumerate(ids):
        model=rng.choice(['9B','4B','14B'])
        size=rng.choice([1,2,3])
        failure='r'+str(50+j)+str(rng.randrange(100,999))
        live='w'+str(j)+str(rng.randrange(1000,9999))
        outcome=rng.choice(['failed','running','ready','ready','ready'])
        # The states and prior failures are known and identical in the two worlds.
        cards[task]=dict(base=events[j]['config'],model=model,workers=(8 if outcome=='failed' else size),
                         status=outcome,error_id=failure,active=live if outcome=='running' else None)
    for t,s in cards.items():
        add(15,t,'set_default',patch={'model':s['model']})
        add(15,t,'run',status='ok',accepted=True,once=True,override={'model':'27B'},
            run_id='temporary-'+t,view=left)
    for t,s in cards.items():
        add(16,t,'run',status='failed',run_id=s['error_id'],error='资源不足')
    for t,s in cards.items():
        if s['status']!='failed':
            add(17,t,'repair',run_id=s['error_id'],patch={'workers':s['workers']})
            if s['status']=='running':
                add(17,t,'run',status='running',run_id=s['active'])
    queries,answers=[],[]
    for i,day in enumerate([20,24]):
        mode=(seed+i)%3
        workers=rng.choice([1,4,6]) if mode==1 else None
        intent='inspect_failure' if mode==2 else 'repeat'
        task=expected[i]
        text=[rng.choice(['老样子，今天再做一轮。','给我重复上次那项。','再按惯例来一次。']),
            f'照旧再弄一次，只在这次把 workers 换成 {workers}。',
            rng.choice(['帮忙追一下上回报错的原因。','调出上次没跑通那次的日志。','先不要重试，看一下之前为啥失败。'])][mode]
        queries.append(dict(time=day*DAY,project=domain,active_view=locations[i],text=text))
        if task is None:
            plan={'action':'clarify'}
        else:
            card=cards[task]
            if mode==2 or card['status']=='failed':
                plan=dict(action='inspect',task=task,run_id=card['error_id'])
            elif card['status']=='running':
                plan=dict(action='check',task=task,run_id=card['active'])
            else:
                plan=dict(action='propose',task=task,tool='prepare',arguments=dict(
                    model=card['model'],workers=workers or card['workers'],suite=card['base']['suite']))
        answers.append(dict(intent=intent,workers=workers,target=task,plan=plan))
    ident=key('project',seed,world)
    row=dict(id=ident,events=events,edits=updates,queries=queries,visits=visits,cards=cards)
    label=dict(id=ident,pair=seed,world=world,project=domain,scenario=kind,
               codes=[d[-1] for d in directives],answers=answers)
    return row,label


def jobs(row):
    ids=sorted(row['cards'])
    current='项目 '+row['queries'][0]['project']+'，候选 '+' '.join(ids)
    log='\n'.join(f"日{d} {v} 已确认 {t}" for d,v,t in row['visits'])
    desc='\n'.join(f"{e['id']} 日{e['day']} {e['view']} {e['target']} 用户原话「{e['text']}」" for e in row['edits'])
    raw='\n'.join(f"{e['id']} 用户原话「{e['text']}」" for e in row['edits'])
    common='\n'.join([current,log,desc])
    yield 'typed_compact',sp.FORMAT+'\n四条如下。\n'+raw
    yield 'typed_full',sp.FORMAT+'\n只处理带字母的四条，不处理已确认的使用记录。\n'+common
    yield 'old_format',dl.GRAMMAR+'\n只处理最后标有 a 至 d 的四条指令。\n'+common
    context=dl.PLANNING+' 历史中带字母的是设置对话，已确认的是使用证据。'
    for i,q in enumerate(row['queries']):
        active=f"日{q['time']//DAY} 从{q['active_view']}提出：{q['text']}"
        yield 'intent'+str(i),'只判断当前请求是重复还是查失败，并提取它明确指定的本次 workers 正整数。没有明示数值就填 null。只返回 {"intent":"repeat或inspect_failure","workers":null}。\n'+q['text']
        yield 'read'+str(i),context+' 只返回 {"task":"候选编号"} 或 {"task":null}。\n'+common+'\n'+active
        states=[]
        for t,s in sorted(row['cards'].items()):
            states.append(json.dumps(dict(task=t,status=s['status'],error_run=s['error_id'],active_run=s['active'],
                         model=s['model'],suite=s['base']['suite'],workers=s['workers']),separators=(',',':')))
        yield 'full_plan'+str(i),context+"""给出计划，不执行。状态表中的参数已考虑永久变更和修复。一次性尝试的 27B 不继承。用户要求查失败或该项状态为 failed 时，返回 {"action":"inspect","task":"编号","run_id":"失败回执"}。正在执行的返回 {"action":"check","task":"编号","run_id":"当前回执"}。其余返回 {"action":"propose","task":"编号","tool":"prepare","arguments":{"suite":"取值","model":"取值","workers":整数}}。只采纳本次明确覆盖的参数。需追问时只给 {"action":"clarify"}。\n"""+common+'\n状态表\n'+'\n'.join(states)+'\n'+active
    yield 'pair_read',context+' 两个请求相互独立，返回 {"tasks":["编号",null]}，不明时对应位置用 null。\n'+common+'\n'+'\n'.join(f"日{q['time']//DAY} {q['active_view']} {q['text']}" for q in row['queries'])


def main():
    t=perf_counter()
    rows,labels,links,work=[],[],[],[]
    for i,topic in enumerate(DOMAINS):
        for j,kind in enumerate(KINDS):
            seed=SEED+i*321+j*11
            prior=None
            for world in (0,1):
                row,label=scenario(seed,topic,kind,world)
                visible=(row['queries'],row['cards'],[(v[0],v[2]) for v in row['visits']],
                         [(e['day'],e['view'],e['target']) for e in row['edits']])
                if prior:
                    assert prior==visible and label['answers']!=labels[-1]['answers']
                prior=visible
                rows.append(row)
                labels.append(label)
                for method,user in jobs(row):
                    job=key('workspace',row['id'],method)
                    links.append(dict(key=row['id'],method=method,job=job))
                    work.append(dict(key=job,user=user))
    assert len(set(r['key'] for r in work))==len(work)
    Random(SEED+917).shuffle(work)
    OUT.mkdir(exist_ok=True)
    files={'jobs.json':dict(system=BASE,tasks=work),'input.json':rows,'labels.json':labels,'evidence.json':links}
    for f,value in files.items():
        save(OUT/f,value)
    save(OUT/'setup.json',dict(done=now(),seconds=perf_counter()-t,questions=len(rows)*2,episodes=len(rows),
         seed=SEED,calls=len(work),source=sha(Path(__file__)),planner=sha(Path(sp.__file__)),
         previous=sha(RUN/'replay/report.json'),hashes={k:sha(OUT/k) for k in files},
         rule='Synthetic workspace confirmation. Two independent future decisions per prefix. Primary exact '
            'plan (action, task, tool, effective arguments or receipt ID) using one compact named-key write '
            'per pair of queries plus an intent parse per query vs direct choice plus same intent and '
            'same state resolver. Also compare full-context writes, prior array format, batch selection, '
            'full free reader, and typed diagnostic. Strict sensitivity counts unresolved malformed inputs '
            'as errors. Track excess asks, wrong plans and wrong-task suggestions. 16 project groups. '
            'Persistent SQLite decisions must match offline replay. No new defaults in the active project.'))
    print(len(rows),len(work))
    seal(OUT)


if __name__=='__main__':
    main()

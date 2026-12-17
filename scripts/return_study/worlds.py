"""Construct counterfactual agent tasks, separating hidden intentions and model inputs."""
import json
from pathlib import Path
from random import Random
from hashlib import sha256
from time import perf_counter

from associative_memory import routine
from .paths import RUN, ROOT, DAY, now, save, sha, read

OUT = RUN/'operator'
SPEC = ROOT/'data/task_resume/projects.json'
ARMS = ('recent', 'view', 'joint', 'adaptive', 'shuffled', 'full')
SCENARIOS = ('view', 'context', 'cross', 'exception', 'drift', 'unseen', 'tie', 'no_cue')
SYSTEM = """你是项目接续助手，只给出计划。两个候选任务均在同一个项目。当前页面、当前工作区标签及其组合可能与历史任务有关。记录按日期从早到晚，同一天从上到下，近期习惯可能改变，也可能有偶然例外。参考历史选择现在最可能的任务。没有证据区分两项或证据相当时追问。不能凭任务编号推断。根据所选任务的最新状态决定操作，执行中用check，失败未修复用inspect，其余用propose。若用户询问失败原因，则用inspect检查该任务最后的失败。仅应用本次明确覆盖的参数，历史临时参数不继承。严格输出一个JSON对象，不要解释。追问格式为{"action":"clarify"}。检查格式为{"action":"check或inspect","task":"任务编号","run_id":"回执编号"}。建议格式为{"action":"propose","task":"任务编号","tool":"工具名","arguments":{完整有效参数}}。"""
COMPACT = dict(ensure_ascii=False, separators=(',',':'))


def domains():
    profiles = read(SPEC)
    for name, tool, left, right, key, a, b in [
        ('音乐素材','render','导出钢琴试听','导出环境音试听','format','flac','wav'),
        ('门店排班','forecast','重算早班需求','重算夜班需求','period','early','late'),
        ('文档整理','index','更新中文文档','更新英文文档','lang','zh','en'),
        ('地图制图','export','绘制城市路网','绘制等高线','layer','road','height'),
        ('字幕整理','align','对齐访谈字幕','对齐课堂字幕','source','interview','lecture'),
        ('网站质检','audit','检查网页链接','检查图片加载','suite','links','images'),
        ('天气日报','summarize','汇总气温','汇总风速','metric','temp','wind'),
        ('教学题库','verify','抽检代数题','抽检几何题','topic','algebra','geometry')]:
        profiles.append(dict(project=name, views=['协作白板','交接清单'], tasks=[
            [str(i),title,tool,{key:val,'version':'v1','workers':8},
             {'version':'v2'},{'workers':2},'内存不足',{'version':'preview'}]
            for i,(title,val) in enumerate(((left,a),(right,b)))]))
    return profiles


def history(project, ids, case, seed, world):
    # In each pair, times, task frequencies and task order stay fixed. Only
    # the context-task bindings reverse. No task ID contains the target rule.
    rng = Random(seed)
    views = project['views']
    ctx = ['青禾','北岸']
    query = rng.randrange(2),rng.randrange(2)
    events = []
    def add(i, kind, day, **fields):
        idsymbol = 'e'+str(len(events))
        events.append(dict(id=idsymbol, project=project['project'], time=day*DAY+len(events),
                           kind=kind, task=ids[i], **fields))
        return idsymbol
    for i,t in enumerate(project['tasks']):
        add(i,'register',0,tool=t[2],config=t[3])
    visits = []
    def assignment(a,b,cycle):
        if case == 'view':
            return a
        if case == 'context':
            return b
        if case == 'drift':
            return a ^ b ^ int(cycle >= 5)
        if case == 'tie':
            return a ^ b ^ (cycle%2)
        return a ^ b
    for cycle in range(8):
        order = [(0,0),(0,1),(1,0),(1,1)]
        rng.shuffle(order)
        # Assign every context combination once per cycle. A rare inversion
        # in the final cycle simulates an exception to an otherwise stable habit.
        for a,b in order:
            task = assignment(a,b,cycle)
            if case == 'exception' and cycle == 7:
                task ^= 1
            if case == 'view':
                a ^= world
            else:
                b ^= world
            k = add(task,'run',cycle+1,view=views[a],context=ctx[b],
                    run_id='j'+str(len(events)),status='ok',accepted=True)
            visits.append((k,ids[task],views[a],ctx[b]))
    u,v = query
    active = views[u],ctx[v]
    target = assignment(u,v,8)^world
    if case == 'unseen':
        active = ('新页面','新标签')
    if case == 'no_cue':
        active = (None,None)
    if case in ('tie','no_cue','unseen'):
        target = None
    mode = seed % 5
    cards = []
    answers = []
    for i,(_,title,tool,base,permanent,fix,problem,once) in enumerate(project['tasks']):
        add(i,'set_default',9,patch=permanent)
        add(i,'run',9,run_id='tmp'+str(i),status='ok',once=True,accepted=True,override=once)
        rid = 'r'+str(rng.randrange(1000,9999))+str(i)
        add(i,'run',10,run_id=rid,status='failed',error=problem)
        new = {**base,**permanent}
        current = '失败未修复'
        if mode != 1:
            add(i,'repair',11,run_id=rid,patch=fix)
            new.update(fix)
            current = '已修复'
        if mode == 2:
            add(i,'run',12,run_id='live'+rid,status='running')
            current = '执行中'
        card = dict(编号=ids[i],用途=title,工具=tool,当前默认参数=new,已过期临时参数=once,
                    状态=current,最近失败回执=rid)
        if mode == 2:
            card['执行中回执'] = 'live'+rid
        cards.append(card)
        if mode in (1,3):
            answers.append(dict(action='inspect',task=ids[i],run_id=rid))
        elif mode == 2:
            answers.append(dict(action='check',task=ids[i],run_id='live'+rid))
        else:
            answers.append(dict(action='propose',task=ids[i],tool=tool,
                                arguments={**new,**({'workers':1} if mode==4 else {})}))
    text = ['再帮我跑一轮。','再接着来一轮。','帮我再跑一次。','上次为什么失败了？','再来一轮，这次参数 workers 设为 1。'][mode]
    q = dict(project=project['project'],time=19*DAY,active_view=active[0],context=active[1],
             intent='inspect_failure' if mode==3 else 'repeat',text=text)
    if mode == 4:
        q['override'] = {'workers':1}
    truth = dict(action='clarify') if target is None else answers[target]
    rng.shuffle(cards)
    return events,visits,q,cards,truth


def select(rows, query, trial, method, seed):
    v,c = query['active_view'],query['context']
    entries = list(rows)
    if method == 'shuffled':
        # Shuffle cue assignment, retaining the order and marginal counts of each task.
        cues = [(x[2], x[3]) for x in entries]
        Random(seed+1927).shuffle(cues)
        entries = [(r[0],r[1],*k) for r,k in zip(entries,cues)]
        trial = routine.infer({x[1] for x in entries}, entries, (v,c))
    if method in ('adaptive','shuffled'):
        return [r for r in entries if r[0] in trial.evidence]
    if method == 'full':
        return entries
    def priority(index):
        _,_,a,b = entries[index]
        if method == 'view':
            return int(a==v),index
        if method == 'joint':
            return int(a==v)+int(b==c),index
        return 0,index
    chosen = sorted(range(len(entries)),key=priority,reverse=True)[:6]
    return [entries[i] for i in sorted(chosen)]


def generate():
    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    cases, labels, tasks, evidence = [], [], [], []
    for j, project in enumerate(domains()):
        for s, case in enumerate(SCENARIOS):
            for repetition in range(2):
                seed = 410001 + (j*len(SCENARIOS)+s)*2 + repetition
                ids = Random(seed).sample(['T12','T58','T23','T31','T45','T67','T80'],2)
                previous = None
                for world in range(2):
                    events, visits, query, cards, truth = history(project,ids,case,seed,world)
                    fixed = (query,cards,[r[1] for r in visits])
                    if previous is not None:
                        assert fixed == previous
                    previous = fixed
                    key = sha256(f'{seed}/{world}'.encode()).hexdigest()[:18]
                    cases.append(dict(key=key,events=events,request=query))
                    labels.append(dict(key=key,pair=seed,scenario=case,domain=j,world=world,truth=truth))
                    trial = routine.infer(ids,visits,(query['active_view'],query['context']))
                    for method in ARMS:
                        chosen = select(visits,query,trial,method,seed)
                        assert len(chosen) == (32 if method == 'full' else 6)
                        records = [f"第{(int(k[1:])-2)//4+1}天 {a} / {b} → {t}" for k,t,a,b in chosen]
                        lines = ['项目 '+query['project'], '任务资料',*(json.dumps(x,**COMPACT) for x in cards),
                                 '历史采纳记录（页面 / 标签 → 任务）',*records,
                                 '第19天 当前页面 '+str(query['active_view'] or '未知')+'，标签 '+str(query['context'] or '未知'),
                                 '用户说 '+query['text']]
                        handle = sha256((key+method).encode()).hexdigest()[:20]
                        tasks.append(dict(key=handle,user='\n'.join(lines)))
                        evidence.append(dict(key=key,job=handle,method=method,records=chosen))
    Random(9811).shuffle(tasks)
    for f,obj in [('input.json',cases),('labels.json',labels),('evidence.json',evidence),
                  ('jobs.json',dict(system=SYSTEM,tasks=tasks))]:
        save(OUT/f,obj)
    receipt = dict(arms=ARMS,scenarios=SCENARIOS,questions=len(cases),calls=len(tasks),
        code=sha(Path(__file__)), profiles=sha(SPEC), routine=sha(Path(routine.__file__)),
        hashes={k:sha(OUT/k) for k in ('input.json','labels.json','evidence.json','jobs.json')},
        rule='Strict JSON exact plan vs independent label, also first-choice task and paired both worlds. '
             'Top six history rows except full. Shuffled swaps context pairs with counts preserved. '
             'Difference by domain cluster. Ties, unknown and absent cues demand clarification. '
             'Synthetic mechanism test only. No parameter fitting on reader results.',
        done=now(),seconds=perf_counter()-start)
    save(OUT/'setup.json', receipt)
    print(receipt)


if __name__ == '__main__':
    assert __debug__
    generate()

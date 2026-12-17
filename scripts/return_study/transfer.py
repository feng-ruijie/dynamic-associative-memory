"""Three-task transfer study. No task labels or hidden scenarios leave the scorer."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from collections import Counter
from associative_memory import context_binding as cb, routine, task_resume
from .paths import DAY, now, read, save, sha
from .tune import TARGET
from .seal import seal
from .plans import clean

ENVIRONMENTS = [
 ('展览布置','preview','zone','entry gallery exit','导览图 展板图 合影区'),
 ('课表排班','arrange','track','lab theory seminar','实验课 理论课 研讨课'),
 ('资料压缩','compress','codec','png flac zip','图片素材 讲座录音 项目归档'),
 ('快递调度','dispatch_plan','region','east west north','东区 西区 北区'),
 ('影像修复','restore','defect','noise tear blur','除噪 修补 去模糊'),
 ('播客剪辑','mix','source','talk show story','访谈 周播 故事'),
 ('馆藏清点','scan','shelf','books periodicals maps','图书 期刊 地图'),
 ('跑步训练','report','route','hill lake track','山路 环湖 跑道'),
 ('果园监测','daily','sensor','rain soil sun','雨量 土壤 光照'),
 ('仓库盘点','inventory','category','parts tools equipment','零件 工具 设备'),
 ('乐谱检查','proofread','part','string brass percussion','弦乐 铜管 打击乐'),
 ('排版审校','validate','kind','print ebook web','印刷版 电子版 网页版')]
SCENARIOS = ('view','context','cross','thin','shift','local','outlier','burst','absent','conflict','partial','unseen')
VIEWS = ('待办页','汇总页','批注页')
SPACES = ('琥珀','石青','绛红')
ARMS = ('parse','recent','joint','summary','full')
SEED = 712187
N = 2
PROMPT = """你是项目接续助手。只提取用户的意图和这一次明确指定的并发数。不要执行。只输出一个 JSON 对象，必须有 intent、workers、task 三个字段。用户要求查询上次失败、原因或故障日志时 intent 为 inspect_failure，要求重做、接着跑、再来一次时为 repeat。workers 只取本次明确给出的正整数，否则写 null。"""
PARSE_ONLY = PROMPT+'这里只给出用户原话，task 必须为 null。'
CHOOSE = PROMPT+"""另请利用页面、标签及其组合和过去的选择判断指的是哪个任务。记录按时间从早到晚，习惯可能改变，重复提交和偶然的例外都可能发生。若不清楚任务或线索不够可靠，task 写 null，否则 task 填候选编号。不能猜测编号的含义。"""


def intention(rng, mode):
    if mode==0:
        return rng.choice(['再接着跑一下。','照平时的来一遍。','把上回那套再做一轮吧。','隔了一周，再来一次。']), 'repeat',{}
    if mode==1:
        return rng.choice(['上回没成功，能查一下原因吗？','看一下之前失败那次的日志。','先别重跑，帮我定位上次的报错。','那次为什么会挂？']), 'inspect_failure',{}
    k = rng.choice((1,3,5,6))
    return rng.choice([f'还是上回那个，这次只开 {k} 个并发。',f'按原来的再跑一次，临时把 workers 调到 {k}。',
                       f'并发数这次用 {k}，其余照旧再来。']), 'repeat',{'workers':k}


def scenario(domain, kind, seed, world, *, cycles=None):
    rng = Random(seed)
    project,tool,field,values,titles = ENVIRONMENTS[domain]
    ids = rng.sample(['J'+str(i) for i in range(11,98)],3)
    a,b = rng.randrange(3),rng.randrange(3)
    shift_axis = 1 if kind in ('context','partial') else 0
    perm = rng.sample(range(3),3)
    days = cycles or (2 if kind=='thin' else 6 if kind=='conflict' else rng.choice([6,7,8,9]))
    pivot = days//2 + 1
    def mapping(i,j,d):
        if kind=='view':
            return perm[i]
        if kind in ('context','partial'):
            return perm[j]
        diff = int((kind=='shift' or (kind=='local' and j==b)) and d>=pivot)
        rotation = (d%3) if kind=='conflict' else 0
        return perm[(i+j+diff+rotation)%3]

    events = []
    def add(task, day, category, **kw):
        t = len(events)
        events.append(dict(project=project,id='m'+str(t),time=day*DAY+t*60000,kind=category,task=ids[task],**kw))
    definitions = []
    for t,value in enumerate(values.split()):
        base = {field:value,'workers':rng.choice((4,8,12)),'profile':'base'}
        add(t,0,'register',tool=tool,config=base)
        definitions.append(dict(title=titles.split()[t],base=base))
    for day in range(1,days+1):
        order = [(i,j) for i in range(3) for j in range(3)]
        rng.shuffle(order)
        for i,j in order:
            task = mapping(i,j,day)
            # Occasional real, accepted exceptions. Duplicate clicks share a date.
            if kind!='conflict' and rng.random()<.085:
                task = (task+rng.choice((1,2)))%3
            rare = (kind in ('outlier','burst') and day==days and j==b)
            if rare:
                task = (mapping(i,j,day)+1)%3
            vi = (i+int(shift_axis==0)*world)%3
            cj = (j+int(shift_axis==1)*world)%3
            for _ in range(5 if rare and kind=='burst' else 1):
                add(task,day,'run',status='ok',accepted=True,view=VIEWS[vi],context=SPACES[cj],
                    run_id='u'+str(len(events)))
    # The truth follows a latent preference, never a ranker's output.
    latent = mapping((a-world*int(shift_axis==0))%3,(b-world*int(shift_axis==1))%3,days+1)
    view,space = VIEWS[a],SPACES[b]
    if kind=='absent':
        view,space = None,None
    if kind=='partial':
        view = None
    if kind=='unseen':
        view,space = '新建页','烟灰'
    uncertain = kind in ('absent','unseen','conflict')
    text,intent,override = intention(rng,seed%3)
    truths = []
    for t,d in enumerate(definitions):
        permanent = {'profile':rng.choice(('blue','green','red'))}
        repair = {'workers':rng.choice((1,2))}
        rid = 'failure-'+str(rng.randrange(1000,9999))+'-'+str(t)
        live = 'working-'+str(rng.randrange(1000,9999))+'-'+str(t)
        add(t,days+1,'set_default',patch=permanent)
        add(t,days+1,'run',run_id='tmp'+str(t),status='ok',accepted=True,once=True,
            override={'profile':'sandbox'},view=view,context=space)
        add(t,days+1,'run',run_id=rid,status='failed',error='资源不足')
        state = rng.choice(('ok','ok','ok','failed','running'))
        if state!='failed':
            add(t,days+1,'repair',run_id=rid,patch=repair)
            if state=='running':
                add(t,days+1,'run',run_id=live,status='running')
        if intent=='inspect_failure' or state=='failed':
            answer = dict(action='inspect',task=ids[t],run_id=rid)
        elif state=='running':
            answer = dict(action='check',task=ids[t],run_id=live)
        else:
            answer = dict(action='propose',task=ids[t],tool=tool,
                          arguments={**d['base'],**permanent,**repair,**override})
        truths.append(answer)
    request = dict(project=project,active_view=view,context=space,time=(days+9)*DAY,text=text)
    truth = dict(action='clarify') if uncertain else truths[latent]
    order = rng.sample(range(3),3)
    cards = [ids[k]+' '+definitions[k]['title'] for k in order]
    return events,request,cards,dict(truth=truth,intent=intent,override=override,days=days)


def controls(events,q,options,seed):
    tasks,_,accepted = task_resume._replay(events,q['project'])
    v,c = q['active_view'],q['context']
    joint = [r for r in accepted if (r['view'],r['context'])==(v,c)]
    view = [r for r in accepted if r['view']==v]
    keys = [(r['view'],r['context']) for r in accepted]
    Random(seed+371).shuffle(keys)
    shuffled = [dict(r,view=a,context=b) for r,(a,b) in zip(accepted,keys)]
    def count(seq):
        votes = Counter(r['task'] for r in seq).most_common()
        return votes[0][0] if votes and (len(votes)==1 or votes[0][1]>votes[1][1]) else None
    def predict(stream=accepted,**kw):
        return cb.bind(tasks,stream,v,c,**{**options,**kw})
    main = predict()
    old = routine.infer(tasks,[(r['id'],r['task'],r['view'],r['context']) for r in accepted],(v,c))
    choices = dict(latest=accepted[-1]['task'],view=count(view),joint=count(joint),
                   last_joint=joint[-1]['task'] if joint else None, first_joint=joint[0]['task'] if joint else None,
                   routine=old.choice(.7),stable=predict(drift=0.).task,uncapped=predict(collapse=False).task,
                   no_pair=predict(projections=('overall','view','context')).task,
                   shuffled=predict(shuffled).task,adaptive=main.task,always_ask=None)
    return choices,main,accepted


def compose(key,accepted,q,cards,trial):
    v,c = q['active_view'],q['context']
    jobs = []
    indexes = list(range(len(accepted)))
    def score(i):
        r = accepted[i]
        return int(r['view']==v)+int(r['context']==c),i
    matching = sorted(sorted(indexes,key=score,reverse=True)[:8])
    common = ['项目 '+q['project'],'候选 '+' / '.join(cards),'当前页面 '+str(v or '未知')+'，标签 '+str(c or '未知')]
    for arm in ARMS:
        if arm=='parse':
            system = PARSE_ONLY
            lines = []
        else:
            system = CHOOSE
            lines = list(common)
            if arm=='summary':
                lines += ['根据采纳历史推断的任务支持度 '+json.dumps({t:round(p,3) for t,p in trial.masses.items()}),
                          '记忆模块建议 '+(trial.task or '先追问')]
            else:
                selected = dict(recent=indexes[-8:],joint=matching,full=indexes)[arm]
                lines.append('历史采纳记录，依次为日期、页面、标签、任务')
                for i in selected:
                    r = accepted[i]
                    lines.append(f"{r['time']//DAY} {r['view']} {r['context']} {r['task']}")
        lines.append('用户说 '+q['text'])
        job = sha256((key+arm).encode()).hexdigest()[:20]
        # The reader has one shared system turn. Per-arm instructions remain part of the request.
        jobs.append((arm,dict(key=job,user=system+'\n'+'\n'.join(lines))))
    return jobs


def main():
    start = perf_counter()
    options = read(TARGET/'policy.json')
    jobs,links,labels,inputs,forecasts = [],[],[],[],[]
    for j in range(len(ENVIRONMENTS)):
        for k,kind in enumerate(SCENARIOS):
            for rep in range(N):
                seed = SEED+j*1009+k*31+rep
                previous = None
                for world in (0,1):
                    events,q,cards,label = scenario(j,kind,seed,world)
                    key = sha256(f'transfer/{seed}/{world}'.encode()).hexdigest()[:18]
                    actions,trial,accepted = controls(events,q,options,seed)
                    fixed = (q,cards,[(r['time'],r['task']) for r in events])
                    if previous is not None:
                        assert previous==fixed
                    previous = fixed
                    inputs.append(dict(key=key,events=events,request=q,cards=cards))
                    labels.append(dict(key=key,pair=seed,world=world,scenario=kind,domain=j,**label))
                    forecasts.append(dict(key=key,actions=actions,trace=trial.__dict__))
                    for method,job in compose(key,accepted,q,cards,trial):
                        jobs.append(job)
                        links.append(dict(key=key,method=method,job=job['key']))
    assert len({r['key'] for r in jobs})==len(jobs)
    Random(SEED+13).shuffle(jobs)
    files = {'input.json':inputs,'labels.json':labels,'evidence.json':links,'forecasts.json':forecasts,
             'jobs.json':dict(system='只按请求返回严格的JSON对象。不得调用工具。',tasks=jobs)}
    for name,value in files.items():
        save(TARGET/name,value)
    setup = dict(done=now(),seconds=perf_counter()-start,questions=len(labels),calls=len(jobs),
             code=sha(Path(__file__)),engine=sha(Path(cb.__file__)),fit=sha(TARGET/'fit.json'),options=options,
             hashes={k:sha(TARGET/k) for k in files},arms=ARMS,scenarios=SCENARIOS,seed=SEED,
             primary='Exact action, task, tool and all parameters or run ID, or a justified clarification. '
                     'Compare adaptive vs joint count using the same intent-only model output and journal. '
                     'Report per-scenario results, world pairs, equal-domain clustered intervals. '
                     'Secondary: compare reader selection policies sharing a task-state resolver. '
                     'Strict JSON intent, task and workers fields. Invalid, truncated and unsupported outputs fail. '
                     'Intervention compares swapped cue assignments with identical request, task sequence and state. '
                     'No hidden target or scenario exposed. Synthetic known process, not a frequency estimate.')
    save(TARGET/'setup.json',setup)
    print(len(labels),len(jobs),setup['seconds'])
    seal(TARGET,batch=12)


if __name__=='__main__':
    assert __debug__
    main()

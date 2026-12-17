"""Hold-out multi-record recovery. Same timeline and catalog, different cue assignments."""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from random import Random
from pathlib import Path
from time import perf_counter
import json

from associative_memory import memory_bundle as mb
from scripts.return_study.seal import seal
from .fit import RUN, DEPLOY, PREVIOUS, DAY, save, read, sha, now

ARMS = ('recent','marginal','joint','global','local','shuffled')
SCENES = ('short','stable','mixed','switch','local','exception','burst','partial')
PROJECTS = ('数据核对','回归验证','文献处理','模型测试','音轨混合','服务统计','标签检查','图表生成',
            '接口测量','图片处理','文稿排印','日志导入')
ROLES = ('script','source','settings')
VIEWS = ('分析页','设计页','跟踪页')
STREAMS = ('冬青','青松','银杏')
SYS = """你需要用记忆中的三份资料拟定一次重复任务的参数，不执行。只输出严格 JSON 对象，字段恰好为 script、source、profile、workers。前三项是字符串，workers 是正整数。使用当前默认值，历史临时试验已过期，已确认的永久修复应生效。用户本次明确指定的值优先。"""
SEED = 7348301


def codes(rng):
    return [s+str(rng.randint(100,999)) for s in rng.sample(['X','Y','Z','H','V','B','F'],3)]


def generate(domain,scene,seed,world):
    rng = Random(seed)
    pool = {k:[k+'/'+z for z in codes(rng)] for k in ROLES}
    catalog = {}
    for k in ROLES:
        for t,name in zip(pool[k],codes(rng)):
            if k!='settings':
                catalog[t] = {k:name}
            else:
                catalog[t] = dict(profile=name,workers=rng.choice((1,2,3,5,7)))
    previous_temp = {key:codes(rng)[0] for key in pool['settings']}
    # Role-to-cue assignments vary between workspaces. The current request
    # provides neither role hints nor persistent memory identities.
    projection = [0,1,2]
    if scene=='stable':
        projection = [2,2,2]
    if scene=='partial':
        projection = [1,1,1]
    rng.shuffle(projection)
    a,b = rng.randrange(3),rng.randrange(3)
    n = 2 if scene=='short' else rng.randint(7,10)
    swaps = [rng.sample(symbols,3) for symbols in pool.values()]
    def latent(i,j,d):
        values = [i,j,(i+j)%3]
        change = (scene=='switch' or (scene=='local' and j==b)) and d>n//2
        return {role:swaps[t][(values[projection[t]]+int(change))%3] for t,role in enumerate(ROLES)}
    events = []
    for d in range(1,n+1):
        pairs = [(i,j) for i in range(3) for j in range(3)]
        rng.shuffle(pairs)
        for i,j in pairs:
            used = latent(i,j,d)
            rare = d==n and scene in ('burst','exception')
            for role in ROLES:
                if rng.random()<.08 or rare and j==b:
                    used[role] = rng.choice([k for k in pool[role] if k!=used[role]])
            repetitions = 5 if rare and j==b and scene=='burst' else 1
            for repeat in range(repetitions):
                events.append(mb.Activation(d*DAY+len(events)*60000,'r'+str(len(events)),
                     VIEWS[(i+world)%3],STREAMS[(j+world)%3],dict(used)))
    truth = latent((a-world)%3,(b-world)%3,n+1)
    v = None if scene=='partial' else VIEWS[a]
    s = STREAMS[b]
    override = rng.choice((None,None,4,6))
    text = (rng.choice(['过了一周，帮我再跑一轮。','照之前的方案再来一遍。','上次那项再做一次。'])
            if not override else f'再跑一遍。这一轮并发调到 {override}。')
    q = dict(before=(n+8)*DAY,view=v,context=s)
    info = dict(project=PROJECTS[domain],text=text,pool=pool,catalog=catalog,temporary=previous_temp,q=q)
    return events,info,dict(ids=truth,override=override)


def retrieve(events,info,seed,options,control):
    pool,q = info['pool'],info['q']
    v,c = q['view'],q['context']
    all_keys = [(e.view,e.context) for e in events]
    Random(seed+1).shuffle(all_keys)
    fake = [replace(e,view=x,context=y) for e,(x,y) in zip(events,all_keys)]
    local = mb.recall(pool,events,**q,options=options)
    global_fit = mb.recall(pool,events,**q,options=control)
    perm = mb.recall(pool,fake,**q,options=options)
    matched = [e for e in events if (not v or e.view==v) and (not c or e.context==c)]
    result = dict(local=dict(local.selected),shuffled=dict(perm.selected),**{'global':dict(global_fit.selected)},
                  recent=dict(events[-1].used),marginal={},joint={},latest_pair={},first_pair={},best_single={})
    for role,keys in pool.items():
        def top(rows):
            counts = Counter(e.used[role] for e in rows)
            return next((e.used[role] for e in reversed(rows) if counts[e.used[role]]==max(counts.values())),
                        events[-1].used[role])
        part1 = [e for e in events if e.view==v]
        part2 = [e for e in events if e.context==c]
        result['joint'][role] = top(matched)
        result['marginal'][role] = top(part1+part2)
        result['best_single'][role] = top(max([part1,part2],key=lambda rows:
            max(Counter(e.used[role] for e in rows).values(),default=0)/max(1,len(rows))))
        if matched:
            result['latest_pair'][role] = matched[-1].used[role]
            result['first_pair'][role] = matched[0].used[role]
    for arm in result:
        for role in ROLES:
            # Forced retrieval protocol: missing support backs off to latest.
            result[arm].setdefault(role,events[-1].used[role])
    return result,asdict(local)


def values(info,chosen,override):
    ans = {}
    for k in ROLES:
        ans.update(info['catalog'][chosen[k]])
    if override is not None:
        ans['workers'] = override
    return ans


def message(info,chosen):
    data = info['catalog']
    prefs = data[chosen['settings']]
    return '\n'.join([info['project']+'。恢复这次运行的参数。',
        '脚本记录　script = '+data[chosen['script']]['script'],
        '数据记录　source = '+data[chosen['source']]['source'],
        '设置记录　长期 profile = '+prefs['profile']+'，原 workers = 8。上次临时 profile = '+
        info['temporary'][chosen['settings']]+'，已失效。故障修复后确认以后 workers 改为 '+str(prefs['workers'])+'。',
        '用户　'+info['text']])


def main():
    start = perf_counter()
    root = RUN/'operator'
    root.mkdir(exist_ok=True)
    params = mb.settings()
    control = read(RUN/'fit.json')['global_only']['settings']
    records,labels,links,jobs,decisions = [],[],[],[],[]
    for domain in range(len(PROJECTS)):
        for mode,scene in enumerate(SCENES):
            for repetition in range(4):
                seed = SEED+domain*1009+mode*31+repetition
                fixed = None
                for world in range(2):
                    events,info,target = generate(domain,scene,seed,world)
                    signature = ([e.used for e in events],info)
                    if fixed is not None:
                        assert fixed==signature
                    fixed = signature
                    key = sha256(f'cards/{seed}/{world}'.encode()).hexdigest()[:18]
                    choices,trace = retrieve(events,info,seed,params,control)
                    records.append(dict(key=key,inputs=info,history=[asdict(e) for e in events]))
                    decisions.append(dict(key=key,retrieved=choices,trace=trace))
                    truth = values(info,target['ids'],target['override'])
                    labels.append(dict(key=key,domain=domain,scenario=scene,pair=seed,world=world,truth=truth,**target))
                    for arm in ARMS:
                        code = sha256((key+arm).encode()).hexdigest()[:20]
                        jobs.append(dict(key=code,user=message(info,choices[arm])))
                        links.append(dict(key=key,method=arm,job=code))
    Random(SEED).shuffle(jobs)
    assert len({r['key'] for r in labels})==len(labels)
    files = {'input.json':records,'labels.json':labels,'forecasts.json':decisions,
             'evidence.json':links,'jobs.json':dict(system=SYS,tasks=jobs)}
    for name,data in files.items():
        save(root/name,data)
    setup = dict(arms=ARMS,scenarios=SCENES,questions=len(records),calls=len(jobs),done=now(),
        seed=SEED,settings=params,global_control=control,implementation=sha(Path(mb.__file__)),
        engine=sha(Path(mb.lb.__file__)),script=sha(Path(__file__)),seconds=perf_counter()-start,
        hashes={k:sha(root/k) for k in files},
        primary='Complete recovery of the three latent role IDs at budget three, local vs global-only '
          'and exact-pair vote. Also strict JSON plan on the first BF16 output, wrong arguments count as wrong. '
          'Report candidate support, selective coverage, and both worlds correct. Cluster by domain. '
          'Forced retrieval takes the largest mass even below the suggestion threshold, with latest fallback '
          'if no evidence for the role. Never use forced results for action. Same words and timing in both worlds.')
    save(root/'setup.json',setup)
    print(len(records),len(jobs),round(setup['seconds'],2))
    seal(root)


if __name__=='__main__':
    assert __debug__
    main()

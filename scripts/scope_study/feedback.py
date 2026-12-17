"""Counterfactual retention after a temporary user intervention expires."""
from pathlib import Path
from time import perf_counter
from random import Random
from associative_memory import conditional_usage as cu
from .io import RUN,key,now,read,save,sha,seal

OUT=RUN/'feedback'
SEED=4132557
N=640
HORIZON=9
MODES=('all','raw','last','freeze','quarantine','confirm','ask_quarantine','ask_once')
BASE="""你是长期协作助手。只处理给出的信息，严格输出要求的 JSON。任务代号没有语义，不能根据编号猜测。"""
SCOPE="""从用户更改习惯的指令中提取生效范围和连续天数。仅本页面填 page，项目各处通用填 project。固定的长期设置填 null 天，今天算第一天，一周为7天。只输出 {"region":"page或project","days":整数或null}。"""
DIRECT="""一段临时试用刚结束，现在用户只说再来一次。历史按日期列出。判断用户现在要接续哪项任务，不能执行。线索不够时追问。仅给出 {"task":"代号"} 或 {"task":null}。"""


def produce(seed):
    rng=Random(seed)
    old,temporary,other=rng.sample([f'B{i}' for i in range(11,96)],3)
    page,second=rng.sample(['议程板','复核间','项目角','评估卡','日程窗','评阅区','执行页','复查表'],2)
    length=rng.choice([2,3,5,7,10,14])
    region=rng.choice(('page','project'))
    first=rng.randint(12,20)
    stop=first+length
    strength=rng.uniform(.74,.98)
    observation=rng.choice((1.,1.,.65))
    words='一周' if length==7 and seed%2 else str(length)+'天'
    place=rng.choice(['这个窗口','指定的这张页面','此处的工作页']) if region=='page' else rng.choice(
        ['整个项目','这个项目下每一个界面','项目里的全部页面'])
    phrase=rng.choice([f'从今天起{place}临时用 {temporary}，总共{words}，到时试用结束。',
                       f'给{place}试一下 {temporary}，一共管{words}。从今天开始计。',
                       f'这轮试用持续{words}，含今天，范围是{place}，按 {temporary} 来。'])
    past=[]
    for d in range(1,first):
        if rng.random()<.2:
            continue
        past.append([d,page,old if rng.random()<strength else other])
        if rng.random()<.4:
            past.append([d,second,other])
    repeats=rng.choice((1,1,2,4))
    for d in range(first,stop):
        for _ in range(repeats):
            past.append([d,page,temporary])
        if rng.random()<.4:
            past.append([d,second,temporary if region=='project' else other])
    # Two futures are observationally identical until independent feedback arrives.
    future = []
    for offset in range(HORIZON):
        observed=rng.random()<observation
        unexpected=offset>0 and rng.random()>strength
        future.append(dict(day=stop+offset,observed=observed,exception=unexpected))
    ident=key('retention',seed)
    common=dict(id=ident,view=page,other=second,roster=sorted((old,temporary,other)),history=past,
                directive=phrase,first=first,target=temporary)
    hidden = dict(id=ident,cluster=seed,days=length,region=region,old=old,new=temporary,third=other,
                  followup=future,observation=observation,repeats=repeats,quality=strength)
    return common,hidden


def main():
    start=perf_counter()
    cases,answers,jobs,links=[],[],[],[]
    for seed in range(SEED,SEED+N):
        case,reference=produce(seed)
        cases.append(case)
        answers.append(reference)
        text = case['directive']
        rows = ['候选 '+' '.join(case['roster'])]
        for day,page,task in case['history']:
            rows.append(f'日{day} {page} {task}')
        rows.append(f"日{case['first']}收到指令「{text}」")
        rows.append(f"现在回到{case['view']}，用户说再做一次。")
        for arm,msg in [('scope',SCOPE+'\n'+text),('first',DIRECT+'\n'+'\n'.join(rows))]:
            ident=key(case['id'],arm)
            jobs.append(dict(key=ident,user=msg))
            links.append(dict(key=case['id'],method=arm,job=ident))
    Random(SEED).shuffle(jobs)
    OUT.mkdir(exist_ok=True)
    files={'input.json':cases,'labels.json':answers,'jobs.json':dict(system=BASE,tasks=jobs),'evidence.json':links}
    for name,value in files.items():
        save(OUT/name,value)
    save(OUT/'setup.json',dict(questions=N*2*HORIZON,shared_histories=N,calls=len(jobs),seed=SEED,days=HORIZON,
        code=sha(Path(__file__)),implementation=sha(Path(cu.__file__)),modes=MODES,done=now(),
        seconds=perf_counter()-start,hashes={k:sha(OUT/k) for k in files},
        design='Per prefix, two matched futures: return to original habit or adopt temporary choice. '
          'They differ only AFTER the first forecast. Day 1 deterministic, later choices include exceptions. '
          'Only independently confirmed choices from strictly earlier days may update subsequent scores. '
          'A 4B parse determines the trial end. Invalid parse implies clarification. The alternative full '
          '4B first decision is computed once per common prefix, never repeated as independent evidence.',
        primary='Counterfactual equal-weight comparison: mean cost per day ask_once vs all after a model '
          'parsed trial. Clarification 1, wrong 5, correct 0. Paired 10000 bootstrap by history seed. '
          'Controls use same retention .8, .6 acceptance threshold, one vote per day per page and choice '
          'except raw. Compare ask_quarantine, confirm without abstention, last and freeze. Also typed and '
          'days 2-9 separately. Report sensitivity to adoption prevalence and delayed feedback.'))
    print(len(jobs),flush=True)
    seal(OUT)


if __name__=='__main__':
    main()

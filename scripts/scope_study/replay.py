"""Repeated readout of one frozen memory snapshot at different places and dates."""
from pathlib import Path
from random import Random
from time import perf_counter
import json
from associative_memory import directive_ledger as dl, scope_memory as sm
from .io import RUN,BASE,key,read,sha,save,now,seal

OUT = RUN/'replay'
SEED = 6117920
GROUPS = ('default','locality','limit','nested','negative','obsolete','global_reset','reversal',
          'ambiguous','invalidated','implicit','season')
TOPICS = ('学期归档','门店小票','导览翻译','入库核验','图片格式','镜头校正','标签对齐','路况预报',
          '审稿流程','电量统计','样例验证','教材编排','演练排期','套餐推荐','邮件归类','空气报告','云图拼接','航班查询')
LANGUAGE = {
    'G': ('把它记成咱们这一整个项目的惯用项，之后一律这样。',
          '项目里哪儿进来都一样，今后就认这个。','以后这个项目统统从它开始，作为固定的选择。'),
    'L': ('它只在当前这个面板成为常用方案，别处照旧。','往后每回从现在的窗口进来就找它。',
          '把手头这个界面平时的选择改成它，只影响本界面。'),
    'R': ('删去整个项目的统一预设，单独页面的先不管。','把项目级通用的那条长期约定取消掉。','从现在起不再设项目通用项。'),
    'C': ('这里别再搞特殊了，以后跟项目统一走。','这个窗口的单独安排就此作废。','在这个面板把专用偏好去掉。'),
    'N': ('仅当一轮对比就好，别把习惯改了。','有人说要把它设为常用，我不同意。','暂借来测这一遍，不要存成预设。'),
    'U': ('要换到它一段时间，到底持续多久我没定。','接下来想长期改用这项，但还没决定影响哪些页面。','先转过去一阵子，具体用几天还不好说。')
}


def utterance(code,rng):
    if code in LANGUAGE:
        return rng.choice(LANGUAGE[code])
    reach = '本项目所有界面' if code[0]=='G' else '当前这个面板'
    n = int(code[1:])
    term = rng.choice(['七天','一个星期','一周','7 天']) if n==7 else str(n)+' 天'
    return rng.choice([f'{reach}先用它跑{term}，把今天也算进去。',f'从现在起让{reach}都用这一项，有效期{term}。到时回到原来。',
                       f'这段安排只管{term}，含今天，适用于{reach}。'])


def scene(seed,topic,kind,world):
    rng = Random(seed)
    names = rng.sample(['白板','汇报台','比对页','标注面板','项目视图','校对窗口','日常入口','临时入口'],2)
    left,right = names
    a,b,c,d = rng.sample(['J'+str(i) for i in range(10,99)],4)
    catalog = dict(sorted(zip((a,b,c,d),(topic+'普通版',topic+'候选版',topic+'备用版',topic+'小样'))))
    # All probes share this immutable prefix. None of their own outcomes are appended.
    times = [22,25,27,33]
    places = [left,right,left,left]
    base = [(9,right,b,'G'),(12,left,c,'L'),(16,right,d,'N'),(20,left,a,'N')]
    if kind=='default':
        base[-1]=(20,left,a,'G' if world else 'L')
        places=[right,left,right,right]
        y = [a,c,a,a] if world else [b,a,b,b]
    elif kind=='locality':
        base[1]=(12,left,c,'L' if world else 'G')
        base[-1]=(20,right,d,'G')
        y = [c,d,c,c] if world else [d]*4
    elif kind=='limit':
        base[-1]=(20,left,a,'L7' if world else 'L3')
        times=[22,23,26,27]
        places=[left]*4
        y = [a,a,a,c] if world else [a,c,c,c]
    elif kind=='nested':
        base[2]=(16,left,b,'L14')
        base[-1]=(20,left,d,'L7' if world else 'L3')
        places=[left]*4
        y = [d,d,b,c] if world else [d,b,b,c]
    elif kind=='negative':
        base[-1]=(20,left,d,'N' if world else 'C')
        y = [c,b,c,c] if world else [b]*4
    elif kind=='obsolete':
        base[2]=(16,left,d,'L14')
        base[-1]=(20,left,a,'C' if world else 'L')
        y = [b]*4 if world else [a,b,a,a]
    elif kind=='global_reset':
        base[-1]=(20,right,b,'R' if world else 'N')
        places=[right,left,right,right]
        y = [d,c,d,d] if world else [b,c,b,b]
    elif kind=='reversal':
        base[1]=(12,left,c,'L7')
        base[2]=(16,right,a,'G14')
        base[-1]=(20,right,d,'G' if world else 'N')
        y = [d]*4 if world else [a,a,a,b]
    elif kind=='ambiguous':
        base[-1]=(20,left,a,'U' if world else 'N')
        places=[left]*4
        y = [None]*4 if world else [c]*4
    elif kind=='invalidated':
        base[2]=(16,left,d,'U')
        base[-1]=(20,left,a,'L' if world else 'N')
        places=[left]*4
        y = [a]*4 if world else [None]*4
    elif kind=='implicit':
        base=[(9,left,b,'N'),(12,right,c,'N'),(16,left,d,'N'),(20,right,c,'N')]
        y = [d,a,d,d] if world else [a,d,a,a]
    else:
        base[1]=(12,left,c,'N')
        base[-1]=(20,left,a,'G7' if world else 'L7')
        places=[right,left,right,left]
        times=[22,25,26,27]
        y = [a,a,a,b] if world else [b,a,b,b]
    timeline = []
    # Keep the same tasks and times, swapping only their page bindings in implicit cases.
    reverse = kind=='implicit' and world
    for day in range(1,8):
        active = [(right if reverse else left,a),(left if reverse else right,d)]
        rng.shuffle(active)
        for page,task in active:
            timeline.append(dict(day=day,view=page,target=task,text=''))
    for day,page,task,code in base:
        # A fresh stream per position ensures wording elsewhere is unchanged.
        text = utterance(code,Random(seed+day*393))
        timeline.append(dict(day=day,view=page,target=task,text=text))
    for i,row in enumerate(timeline):
        row['id']='s'+str(i)
    q = [dict(day=day,view=where,text=rng.choice(['再处理一次。','接下来照惯例。','照先前的方案，再来。']))
         for day,where in zip(times,places,strict=True)]
    tag=key('temporal-replay',seed,world)
    return dict(id=tag,cards=catalog,history=timeline,queries=q),dict(id=tag,project=topic,scenario=kind,
              world=world,pair=seed,targets=y,codes=[x[-1] for x in base])


def tasks(item):
    h = item['history']
    q = item['queries']
    lines = ['候选 '+json.dumps(item['cards'],ensure_ascii=False)]
    ordinal = 0
    for r in h:
        if r['text']:
            ordinal += 1
            term = '指令'+str(ordinal)+' '+r['text']
        else:
            term = '日常采纳'
        lines.append(f"日{r['day']} [{r['view']}] {r['target']} {term}")
    common = '\n'.join(lines)
    requests = [f"日{r['day']} [{r['view']}] {r['text']}" for r in q]
    yield 'full_codes',dl.GRAMMAR+'\n只为四条编号指令输出四个代码。日常采纳行不编码。\n'+common
    yield 'short_codes',dl.GRAMMAR+'\n'+'\n'.join(str(i+1)+' '+r['text'] for i,r in enumerate(e for e in h if e['text']))
    yield 'joint_read',dl.PLANNING+'\n分别回答四个独立问题，它们共享同一段历史，不互相影响。只给出 {"tasks":["编号",null,"编号","编号"]}。顺序和题目相同。\n'+common+'\n问题\n'+'\n'.join(requests)
    for i,text in enumerate(requests):
        yield 'read'+str(i),dl.PLANNING+'\n只给出 {"task":"编号"}，需澄清填 {"task":null}。\n'+common+'\n问题 '+text
    for i,event in enumerate(r for r in h if r['text']):
        yield 'edit'+str(i),dl.GRAMMAR+'\n只有一条，请输出一个代码。\n1 '+event['text']


def build():
    begin = perf_counter()
    rows,answers,jobs,links = [],[],[],[]
    for j,domain in enumerate(TOPICS):
        for k,kind in enumerate(GROUPS):
            seed = SEED+101*j+k
            previous = None
            for world in (0,1):
                item,truth=scene(seed,domain,kind,world)
                frozen = (item['cards'],item['queries'],[(e['day'],e['target']) for e in item['history']])
                if previous:
                    assert frozen==previous and truth['targets']!=answers[-1]['targets']
                previous=frozen
                rows.append(item)
                answers.append(truth)
                for method,body in tasks(item):
                    ident = key('replay-job',item['id'],method)
                    links.append(dict(key=item['id'],method=method,job=ident))
                    jobs.append(dict(user=body,key=ident))
    assert len({r['key'] for r in jobs})==len(jobs)
    Random(SEED).shuffle(jobs)
    OUT.mkdir(exist_ok=True)
    files={'input.json':rows,'labels.json':answers,'jobs.json':dict(system=BASE,tasks=jobs),'evidence.json':links}
    for f,payload in files.items():
        save(OUT/f,payload)
    save(OUT/'setup.json',dict(done=now(),seconds=perf_counter()-begin,seed=SEED,
        calls=len(jobs),episodes=len(rows),questions=len(rows)*4,hashes={k:sha(OUT/k) for k in files},
        code=sha(Path(__file__)),engine=sha(Path(dl.__file__)),resolver=sha(Path(sm.__file__)),
        protocol='Fresh date/branch probes. Compare one-pass full history compiled writes vs one-pass direct '
          'batch read on identical history, and four independent full reads. Additional short-write and single '
          'edits. All four queries share the prefix, no feedback leakage. Primary correct task or necessary '
          'ask across all 4 probes; also report strict all-four successes. Equal 18 project clusters bootstrap. '
          'Strict JSON: no regenerated answers. Malformed writes cause barriers, separately score strict failures. '
          'Implicit episodes vary page associations alone. Other episodes vary the instruction wording.'))
    print(len(jobs),len(rows),flush=True)
    seal(OUT)


if __name__=='__main__':
    assert __debug__
    build()

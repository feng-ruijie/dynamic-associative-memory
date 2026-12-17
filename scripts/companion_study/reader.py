"""Auxiliary BF16 interpretation of anonymous features; no paths or raw code in prompts."""
from pathlib import Path
from random import Random
from hashlib import sha256
from collections import defaultdict
from time import perf_counter
import json
import numpy as np
from .collect import RUN,read,sha,save,now
from .prepare import load
from .train import matrix
from .audit import verify,LOCK
from scripts.return_study.seal import seal

OUT = RUN/'reader'
SEED = 867310
ARMS = ('direct','counts','history','estimate')
BASE = """你在做项目记忆排序。已知一次历史修改涉及一个文件，预测当时最可能一同修改的其他文件。下表仅含匿名候选和当时已有的统计，候选顺序随机。根据可用线索，按可能性从高到低选择三个不同的候选。只输出一个JSON对象 {"order":["A","B","C"]}，字母必须出自表格，不能重复。不要解释或给出代码。"""


def key(message):
    return sha256(message.encode()).hexdigest()[:24]


def fields(x):
    if x['is_test']:
        return '测'
    if x['is_doc']:
        return '文'
    if x['is_config']:
        return '配'
    return '其'


def row_profile(x,name,col):
    return float(x[col[name]])


def sample(rows):
    pools = defaultdict(list)
    for i,r in enumerate(rows):
        if r['eligible']:
            h = key(f"reader-{SEED}/{r['repo']}/{r['commit']}")
            pools[r['repo']].append((h,i))
    return [(ident,i) for project in sorted(pools) for ident,i in sorted(pools[project])[:40]]


def compose(label,i,r,orders,confidence,names,x,col):
    def top(k):
        return orders[i,names.index(k)].tolist()
    def feat(k):
        return x[:,col[k]]
    ids = list(dict.fromkeys(top('complete')+top('cohort')+top('direct')+top('decay')+
                              top('lexical')+top('frequency')+list(range(len(x)))))[:15]
    Random(int(label,16)+SEED).shuffle(ids)
    letters = 'ABCDEFGHIJKLMNO'[:len(ids)]
    option = dict(zip(letters,ids))
    prior = dict(zip(top('complete'),confidence[i,names.index('complete')].tolist()))
    header = '本次线索文件为'+('测试' if x[0,col['seed_test']] else '非测试')+'，它此前出现'+str(round(np.expm1(feat('seed_frequency')[0])))+'次。'
    titles = '代号 类别(测/文/配/其) 同目录 同主文件名 词项重合百分数 历史出现次数 距上次修改的提交数'
    summary = {}
    for a,j in option.items():
        v = {k:row_profile(x[j],k,col) for k in ('is_test','is_doc','is_config','same_dir','same_stem','word_overlap',
            'candidate_frequency','candidate_age','count','days','seed_since','seed_hit4','day_decay','hubs')}
        summary[a] = [a,fields(v),int(v['same_dir']),int(v['same_stem']),round(100*v['word_overlap']),
            round(np.expm1(v['candidate_frequency'])),round(np.expm1(v['candidate_age'])),
            int(v['count']),int(v['days']),round(np.expm1(v['seed_since'])),round(100*v['seed_hit4']),
            round(v['day_decay'],2),int(v['hubs']),round(100*prior[j],1) if j in prior else '-']
    jobs = []
    for arm,details,num in [
        ('direct','',7),
        ('counts',' 与线索共同修改次数 共同出现天数',9),
        ('history',' 与线索共同修改次数 共同出现天数 线索此后出现但未共现次数 最近四次共现百分数 衰减分 间接关联数',13),
        ('estimate',' 与线索共同修改次数 共同出现天数 线索此后出现但未共现次数 最近四次共现百分数 衰减分 间接关联数 排序器前三名支持度百分数',14)]:
        text = header+'\n'+titles+details+'\n'+'\n'.join(' '.join(map(str,v[:num])) for v in summary.values())
        jobs.append((arm,dict(key=key(label+arm),user=text)))
    return option,jobs


def build():
    start = perf_counter()
    OUT.mkdir(exist_ok=True)
    forecast,support,names = verify()
    data,sizes = matrix('test')
    rows = load('test')
    starts = np.cumsum(sizes)-sizes
    col = {k:i for i,k in enumerate(read(RUN/'lock.json')['fields'])}
    jobs,links,items = [],[],[]
    for label,i in sample(rows):
        r = rows[i]
        candidates,work = compose(label,i,r,forecast,support,names,data[starts[i]:starts[i]+sizes[i]],col)
        items.append(dict(id=label,repo=r['repo'],index=i,options=candidates))
        for arm,job in work:
            jobs.append(job)
            links.append(dict(key=label,method=arm,job=job['key']))
    Random(SEED).shuffle(jobs)
    assert len(set(r['key'] for r in jobs))==len(jobs)
    files = {'jobs.json':dict(system=BASE,tasks=jobs),'evidence.json':links,'input.json':items}
    for name,payload in files.items():
        save(OUT/name,payload)
    save(OUT/'setup.json',dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),
      sample='First 40 per repository sorted by salted commit hash among known companions, '
             'irrespective of correct retrieval. No labels in candidate generation. 15 slots or all if fewer. '
             'Anonymous categorical indicators and numbers only; no project paths, texts or commit identifiers.',
      primary='Strict list Hit@3 history vs direct. Same anonymized roster and order. Invalid first response '
              'is a miss. Compare to counts, three learned estimates shown and the original CPU ranker. '
              'Auxiliary analysis; same held repositories, not independent replication.',
      seed=SEED,arms=ARMS,questions=len(items),calls=len(jobs),source=LOCK,
      hashes={k:sha(OUT/k) for k in files}))
    print(len(items),len(jobs))
    seal(OUT)


if __name__=='__main__':
    assert __debug__
    build()

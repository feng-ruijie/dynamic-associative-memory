"""Intervention on extra evidence with a matched, randomly permuted support table."""
from collections import defaultdict
from random import Random
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from .cold_score import verify,LOCK
from .cold import arrays,load,tr,OUT,sha,save,read,now
from .reader import key
from scripts.return_study.seal import seal

READER = OUT/'reader'
ARMS = ('base','peer','placebo','guided')
SEED=14380
PROMPT = """一份新文件第一次出现在软件项目中，尚无与它直接共同修改的历史。根据匿名候选表找出本轮最可能同时改动的三个已有文件。每个候选标号是一个大写字母。只输出严格JSON对象 {"order":["A","B","C"]}。给出三个不同的有效编号，依相关性排列，不得输出其他内容。"""


def sample(rows):
    buckets = defaultdict(list)
    for i,row in enumerate(rows):
        if row['eligible']:
            z = key('cold-reader-v1/'+row['repo']+'/'+row['commit'])
            buckets[row['repo']].append((z,i))
    return [item for project in sorted(buckets) for item in sorted(buckets[project])[:32]]


def main():
    t = perf_counter()
    READER.mkdir(exist_ok=True)
    preds,values,names = verify()
    x,sizes = arrays('unseen')
    starts = np.cumsum(sizes)-sizes
    rows = load('unseen')
    jobs,links,cases = [],[],[]
    for ident,i in sample(rows):
        rng = Random(int(ident,16)+SEED)
        indices = []
        for method in ('transfer','static','siblings','text','frequency'):
            indices.extend(preds[i,names.index(method)].tolist())
        options=list(dict.fromkeys(indices+list(range(sizes[i]))))[:12]
        rng.shuffle(options)
        keys=dict(zip('ABCDEFGHIJKL',options))
        base,extra,guidance=[],[],[]
        for letter,j in keys.items():
            row = x[starts[i]+j]
            def val(name):
                return float(row[tr.LABELS.index(name)])
            kind='测' if val('is_test') else '文' if val('is_doc') else '配' if val('is_config') else '其'
            base.append([letter,kind,int(val('same_dir')),round(val('word_overlap')*100),
                         round(val('stem_grams')*100),round(np.expm1(val('freq'))),round(np.expm1(val('idle')))])
            extra.append([round(np.expm1(val('hits'))),int(val('top5')),round(val('mass'),2),
                          int(np.expm1(val('day_count'))+.5)])
            guidance.append([round(100*float(1/(1+np.exp(-values[starts[i]+j,names.index('transfer')]))),1)])
        header='编号 类别(测/文/配/其) 同目录 文件名词重合% 主名片段重合% 以往次数 距上次提交数'
        extra_keys=' 同目录其他文件带出它的次数 最相似5个文件中与它共同修改过的个数 间接关联分 相关天数'
        shuffled = rng.sample(extra,len(extra))
        for method in ARMS:
            columns = header+('' if method=='base' else extra_keys)+(' 预测支持度%' if method=='guided' else '')
            data = []
            for k,common in enumerate(base):
                evidence = shuffled[k] if method=='placebo' else extra[k]
                merged = common+([] if method=='base' else evidence)+(guidance[k] if method=='guided' else [])
                data.append(' '.join(map(str,merged)))
            job=key(ident+'/'+method)
            jobs.append(dict(key=job,user=columns+'\n'+'\n'.join(data)))
            links.append(dict(key=ident,method=method,job=job))
        cases.append(dict(id=ident,repo=rows[i]['repo'],index=i,options=keys))
    Random(SEED).shuffle(jobs)
    files={'jobs.json':dict(system=PROMPT,tasks=jobs),'input.json':cases,'evidence.json':links}
    for name,content in files.items():
        save(READER/name,content)
    save(READER/'setup.json',dict(seed=SEED,code=sha(Path(__file__)),source=LOCK,
        arms=ARMS,questions=len(cases),calls=len(jobs),done=now(),seconds=perf_counter()-t,
        protocol='Fixed 12-name roster (or all available), shuffled order held constant. Up to 32 hash-selected '
            'known-companion cases per third-cohort repo. Never condition on correct predictions. '
            'Secondary analysis of already reported cases. Equal-weight per-project Hit@3 peer vs placebo. '
            'Placebo permutes all four indirect features as a block within a query. Keep anonymous base, '
            'order and full set of support values fixed. Guided reveals fitted CPU supports. No paths sent.',
        hashes={name:sha(READER/name) for name in files}))
    print(len(cases),len(jobs))
    seal(READER)


if __name__=='__main__':
    assert __debug__
    main()

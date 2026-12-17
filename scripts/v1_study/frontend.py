"""One independent intent decision per query and one intent-of-write decision per instruction."""
from pathlib import Path
from time import perf_counter
import sys
from scripts.scope_study.io import BASE
from associative_memory.v1 import intent as it
from .common import ROOT,RUN,read,sha,save,now,key,prepare_jobs
from .challenge import DEV,TEST

WRITE="""判断用户希望怎样更新默认偏好。只输出一个大写代码，如 L 或 L3，不输出解释、括号或日期。
G：全项目长期固定。L：只在当前页面长期固定。
G后紧接连续天数：全项目临时设置。L后紧接连续天数：只对当前页面限期设置。比如本页从今天起七天写 L7。一周算 7 天。
C：撤销当前页面单独约定。R：撤销项目默认。
N：仅本次、不同意、引用或不改设置，不写入未来习惯。
U：想换，但范围或期限未说明。
Classify only the actual request. A one-off test is N. If duration or scope remains undecided, answer U. Return one code only.
用户原话
"""


def build(stage):
    t=perf_counter()
    folder=RUN/stage
    cases=read(folder/'prefixes.json')
    work=[]
    links=[]
    for item in cases:
        def add(sample,method,body):
            ident=key('front',sample,item['id'],method)
            work.append(dict(key=ident,user=body))
            links.append(dict(job=ident,key=item['id'],id=sample,method=method))
        for q in item['queries']:
            add(q['id'],'intent',it.instruction(q['text'],format='json'))
        for e in item['events']:
            if e['kind']=='scope':
                add(e['id'],'edit',WRITE+e['text'])
    prepare_jobs(RUN/(stage+'-front'),BASE,work,links,664732,dict(source=sha(folder/'prefixes.json'),
        cases=len(cases),method='Independent workspaces. No labels. Strict four-action JSON, explicit numeric '
             'overrides read deterministically. Single code per visible scope utterance. No retries.',
        build_seconds=perf_counter()-t),sources=(Path(__file__),Path(it.__file__)))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in (DEV,TEST)
    build(sys.argv[1])

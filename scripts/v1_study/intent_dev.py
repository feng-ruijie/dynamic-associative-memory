"""Minimal-pair development set and order controls for the intent regression."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from associative_memory.v1 import intent as it
from scripts.scope_study.io import BASE
from .common import RUN, OLD, prepare_jobs,save,now,read,sha,key

SENTENCES = {
    'repeat': ['再做一次。','再跑一轮','上回的错误处理好了，重新跑。','这次 workers 改成 2，老样子接着跑。','按原方案继续。','沿用昨天的设置再试一遍。','照上回那套执行。','不必诊断，直接重跑。','帮我复跑一下刚才那个。','照例做。','再来一次，最多 4 个并发。','Do it again with three workers.'],
    'inspect_failure':['为什么上次失败了？','先别重新跑，帮我排查报错。','给我调一下失败日志。','只查上次的失败原因。','上轮哪里出了错？','找找上次为什么跑不通。','之前报的错是怎么回事？','定位这次出错的地方。','不要执行，查原因。','把失败那次的错误找出来。','Why did the run fail?','Look at the error log.'],
    'status':['看下进度。','到什么状态了？','之前那一轮跑完了吗？','还在跑吧？','看一下还剩多少。','现在怎么样了？','查查进行到哪一步了。','那批有没有完成？','只要当前进度，不要重试。','任务结束了没？','Is it still running?','Show the current status.'],
    'clarify':['等等。','暂时先放着。','不要再跑了。','先取消任务。','删除历史记录。','上次那个。','我还没说要干什么。','重跑还是看失败原因我没决定。','不用查原因，也不要重做。','先别执行。','Hold off for now.','Stop this task.']
}
LEGACY = '只判断当前请求是重复还是查失败，并提取它明确指定的本次 workers 正整数。没有明示数值就填 null。只返回 {"intent":"repeat或inspect_failure","workers":null}。\n'
PREFIXES = ('','麻烦你，','下面是我的请求。','同一个项目，')
ARMS = ('legacy','reversed','code','json','clear_pair')
CLEAN = """只返回 JSON 对象。intent 字段只能是下列一个值。
repeat 表示要求重复执行，inspect_failure 表示查询以往失败的原因。
另设 workers 字段，本次明确指定的并发正整数，没有指定则填 null。
用户原话\n"""


def prompts(text):
    return dict(legacy=LEGACY+text,
        reversed=LEGACY.replace('repeat或inspect_failure','inspect_failure或repeat')+text,
        clear_pair=CLEAN+text,code=it.instruction(text),json=it.instruction(text,format='json'))


def build():
    start=perf_counter()
    out=RUN/'intent-dev'
    old=read(OLD/'jobs.json')
    old_queries=read(OLD/'input.json')
    q=old_queries[0]['queries'][0]['text']
    assert old['system']==BASE and LEGACY+q in {j['user'] for j in old['tasks']}
    jobs,links,refs=[],[],[]
    for group,values in SENTENCES.items():
        for n,s in enumerate(values):
            for i,prefix in enumerate(PREFIXES):
                text=prefix+s
                k=key('intent-dev',group,n,i)
                refs.append(dict(id=k,template=key(s),text=text,expected=group))
                for method,body in prompts(text).items():
                    if method in ('legacy','reversed','clear_pair') and group not in ('repeat','inspect_failure'):
                        continue
                    jid=key(k,method)
                    jobs.append(dict(key=jid,user=body))
                    links.append(dict(key=k,job=jid,method=method))
    save(out/'labels.json',refs)
    prepare_jobs(out,BASE,jobs,links,17713,dict(
        role='Development. Same system as the earlier regression. Two-class cases test answer-order sensitivity. '
        'Four-class cases compare strict free-text JSON, single-label and local inference. No substitutions.',
        questions=len(refs),reference=sha(out/'labels.json'),build_seconds=perf_counter()-start),
        sources=(Path(__file__),Path(it.__file__)))

if __name__=='__main__':
    build()

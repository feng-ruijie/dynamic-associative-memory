"""Development pairs reverse a user's intent without changing visit order."""
from random import Random
from time import perf_counter
from pathlib import Path
from .io import key,write_jobs,RUN,now,save,sha

SCENARIOS = ('switch','temporary','local','expire','revoke','mention','vague','exception','personal','cascade')
DOMAINS = ('召回实验','数据清洗','语音标注','地图构建','包体检查','文档索引','搜索排序','编译验证',
           '词表更新','报表编制','网页审校','备份检查')
SEED = 449101


def pair(seed,domain,scenario,world):
    rng = Random(seed)
    ids = rng.sample(['K13','M24','Y37','F41','L58','G65','N78','S82'],3)
    a,b,c = ids
    left,right = rng.sample(['复盘页','周报页','数据页','记录页','项目页'],2)
    cards = dict(sorted(zip(ids,(domain+'试验',domain+'对照',domain+'验证'))))
    h,gold = [],{}
    def add(day,view,target,text='',op='use',scope='none',days=0):
        i = 'h'+str(len(h))
        h.append(dict(day=day,view=view,target=target,text=text,id=i))
        gold[i] = dict(op=op,scope=scope,days=days)
    for d in range(1,7):
        first = rng.choice([True,False])
        for page,choice in ([(left,a),(right,c)] if first else [(right,c),(left,a)]):
            add(d,page,choice)
    target = a
    if scenario in ('switch','temporary','local','expire','revoke','mention','vague','exception','cascade'):
        add(7,left,a,'整个项目今后默认用这个。','set','project')
    if scenario=='switch':
        add(9,left,b,'从现在起，项目默认换成它。' if world else '这回试一下就好。','set' if world else 'once','project' if world else 'none')
        target = b if world else a
    elif scenario=='temporary':
        add(9,left,b,'这个项目接下来十天都用这项。' if world else '全项目先按这个跑三天。','window','project',10 if world else 3)
        target = b if world else a
    elif scenario=='local':
        add(9,right,b,'无论在哪个页面，往后都先选它。' if world else '以后只在当前页面优先用这个。',
            'set','project' if world else 'page')
        target = b if world else a
    elif scenario=='expire':
        add(13,left,c,'这个页面临时换成这项，为期四天。' if world else '这个页面先切过去用三天。','window','page',4 if world else 3)
        target = c if world else a
    elif scenario=='revoke':
        add(9,left,b,'今后在这页都跑这个。','set','page')
        add(10,left,b,'不要撤回本页的设置。' if world else '撤销这一页的默认选择。','ignore' if world else 'clear','none' if world else 'page')
        target = b if world else a
    elif scenario=='mention':
        add(8,left,c,'后面整个项目默认改用这项。' if world else '会上提到过它，别动默认。','set' if world else 'ignore','project' if world else 'none')
        target = c if world else a
    elif scenario=='vague':
        add(9,left,b,'暂时改用这个吧。' if world else '只换这一回。','unclear' if world else 'once')
        target = None if world else a
    elif scenario=='exception':
        add(9,left,b,'这个项目以后用它。' if world else '只对这轮生效。','set' if world else 'once','project' if world else 'none')
        for d in (10,11,11,12):
            add(d,left,c)
        target = b if world else a
    elif scenario=='personal':
        add(9,left,b,'今后这页用它。' if world else '临时跑一遍。','set' if world else 'once','page' if world else 'none')
        target = b if world else a
    else:
        add(9,left,c,'这个页面一直用它。','set','page')
        add(12,left,b,'这个页面从今天起五天换成它。' if world else '这一页临时用它两天。','window','page',5 if world else 2)
        target = b if world else c
    ident = key(seed,world)
    item = dict(id=ident,cards=cards,history=h,query=dict(day=16,view=left,text=rng.choice(['再来一轮。','接着做上回那个。','照原来的，再跑一遍。'])))
    return item,dict(id=ident,pair=seed,scenario=scenario,project=domain,world=world,target=target,edits=gold)


def main():
    t = perf_counter()
    cases,labels = [],[]
    for j,domain in enumerate(DOMAINS):
        for k,scenario in enumerate(SCENARIOS):
            for rep in range(2):
                seed = SEED+1009*j+11*k+rep
                last = None
                for world in (0,1):
                    item,label = pair(seed,domain,scenario,world)
                    check = (item['cards'],item['query'],[(r['target'],r['view'],r['day']) for r in item['history']])
                    if last is not None:
                        assert last==check and labels[-1]['target']!=label['target']
                    last = check
                    cases.append(item)
                    labels.append(label)
    folder = RUN/'dev'
    write_jobs(cases,labels,folder,SEED,script=__file__,protocol='Synthetic development only. '
        'Only directive wording changes across worlds. Compare raw full, last six and parsing edits. '
        'Day windows include the issuing day. Latest active explicit scope wins, page before project. '
        'Unresolved lifetime requires clarification. A mention alone leaves earlier valid state unchanged. '
        'All first responses retained; strict JSON for each write and read. No automatic corrections.')
    save(folder/'build.json',dict(done=now(),seconds=perf_counter()-t,source=sha(Path(__file__))))


if __name__=='__main__':
    main()

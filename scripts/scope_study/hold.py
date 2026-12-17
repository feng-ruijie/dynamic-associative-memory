"""Independent paired episodes for the scope parser. No changes after prompt sealing."""
from random import Random
from time import perf_counter
from pathlib import Path
from .io import key,write_jobs,RUN,now,save,sha,read,render

WRITER = """把用户对未来习惯的要求转成记忆更新。只返回 {"op":"操作名","scope":"作用域","days":0}。
只解释用户原话，任务编号、记录日序都不是有效天数。特别注意否定、引用和更正，以用户最终要求为准。
明确设为常用、长期沿用时 op=set。说明连续若干天时 op=window，days 写明天数。只有 window 的 days 可非零。撤销或删除设置时 op=clear。这三类必须判断 scope=page（限当前页面）或 project（全项目）。
其余一律填 scope=none、days=0。只是一回，试验完就恢复用 once。无意更改、仅转述或要求保留设置用 ignore。确实打算换但多久或哪里生效没有说清楚用 unclear。不要把暂时等同于固定天数。"""
TYPES = ('duration','boundary','project','page','clear','quote','vague','nested','restore','retro',
         'exception','interrupt','negation','inherit')
DOMAINS = ('字幕同步','记录脱敏','文献导出','数据迁移','校历检查','合并文稿','照片筛选','门店周报',
           '配件清单','课程回顾','问卷核验','门票汇总','仓储盘点','地图质检','字体适配','图例生成')
SEED = 15721391
ENGLISH = ('Choose this as the project-wide default going forward.',
           'Keep this as the preset for this page only from now on.',
           'Use this just for the current trial, then go back.',
           'Remove this page’s preference. Do not change the project default.',
           'Someone mentioned this option. Leave our settings untouched.',
           'Switch to this for a while. I have not settled the duration yet.')
ZH = {
'project': ['把所有页面平常用的那一项换成这个，后面都照办。','这会儿开始，项目里的常用项就定它了。','这个项目今后不论从哪里进都采用它。'],
'page':['就这个界面，今后打开都用它，别的地方不变。','将它记作眼前这页的固定选项。','下次在此页也选它，后面的每次都一样。'],
'once':['做完这笔切回去，不要记成习惯。','仅供今天这一回对比，做完还是按老办法。','我就拿它验一次结果，不留作预设。'],
'clear':['把当前页面记住的偏好删了，项目级别保持原样。','这张页签的单独约定作废，按项目的来。','移除这里先前的固定选项，让这页跟随全局。'],
'ignore':['“把它设成项目默认”是文档示例，请保持现状。','聊聊这个选项，不用替我设置。','同事建议换，但我还没同意，继续原来的。'],
'unclear':['先改用它一阵，什么时候换回来还没想好。','接下来改成这一项，哪些界面生效我再想想。','试用期先换这个，期限待定。']}
ORDER = ('project','page','once','clear','ignore','unclear')


def directive(name,index):
    return ENGLISH[ORDER.index(name)] if index==3 else ZH[name][index]


def duration(scope,n,index):
    region = '当前这一个页面' if scope=='page' else '项目中的所有页面'
    en = 'this page only' if scope=='page' else 'the entire project'
    return [f'从今天开始，{region}连用{n}天，结束就恢复。',f'在{region}给这项安排{n}天，算上今天。',
            f'就定{n}天，从现在起让{region}采用这个。',f'Starting today use this for {n} days in {en}, then revert.'][index]


def generate(domain,kind,seed,index,world):
    rng = Random(seed)
    a,b,c,d = rng.sample([f'R{n}' for n in range(21,98)],4)
    left,right = rng.sample(['汇总表','抽查台','活动板','归档区','总览','图表窗口','协作台'],2)
    cards = dict(sorted(zip((a,b,c,d),(domain+'流程',domain+'例行版',domain+'备选',domain+'补充版'))))
    h,gold = [],{}
    def add(day,view,target,name='use',n=0,region='none',variant=None):
        i = 'r'+str(len(h))
        if name=='use':
            op,text = name,''
        elif name=='window':
            op,text=name,duration(region,n,index)
        else:
            op,text=('set' if name in ('page','project') else name),directive(name,index if variant is None else variant)
            region = name if op=='set' else ('page' if op=='clear' else 'none')
        h.append(dict(day=day,id=i,view=view,target=target,text=text))
        gold[i]=dict(op=op,scope=region,days=n)
    for day in range(1,rng.randint(5,9)):
        order = [(left,a),(right,d)]
        rng.shuffle(order)
        for v,t in order:
            add(day,v,t)
    if kind not in ('exception','interrupt'):
        add(9,right,a,'project',variant=(index+1)%4)
    ask_day = rng.randint(20,27)
    if kind=='duration':
        add(ask_day-6,left,b,'window',8 if world else 4,'project')
        target = b if world else a
    elif kind=='boundary':
        add(ask_day-5,left,c,'window',6 if world else 5,'page')
        target = c if world else a
    elif kind=='project':
        add(13,right,c,'project' if world else 'page')
        target = c if world else a
    elif kind=='page':
        add(10,left,b,'page' if world else 'project')
        add(14,right,c,'project')
        target = b if world else c
    elif kind=='clear':
        add(12,left,c,'page')
        add(15,left,c,'clear' if world else 'ignore')
        target = a if world else c
    elif kind=='quote':
        add(12,right,b,'project' if world else 'ignore')
        target = b if world else a
    elif kind=='vague':
        add(13,left,b,'unclear' if world else 'once')
        target = None if world else a
    elif kind=='nested':
        add(11,left,b,'page')
        add(ask_day-7,left,c,'window',9,'page')
        add(ask_day-3,left,d,'window',4 if world else 3,'page')
        target = d if world else c
    elif kind=='restore':
        add(11,left,b,'page')
        add(13,left,d,'clear' if world else 'ignore')
        add(ask_day-5,left,c,'window',3,'page')
        target = a if world else b
    elif kind=='retro':
        add(11,left,d,'unclear')
        add(16,left,c,'page' if world else 'once')
        target = c if world else None
    elif kind=='exception':
        add(13,left,b,'page' if world else 'once')
        for _ in range(3):
            add(15,left,c,'once',variant=(index+1)%4)
        target = b if world else a
    elif kind=='interrupt':
        add(11,left,d,'project' if world else 'ignore')
        for day in range(12,18):
            add(day,right,c)
        target = d if world else a
    elif kind=='negation':
        add(10,left,b,'page')
        add(16,left,c,'page' if world else 'ignore')
        target = c if world else b
    else:
        add(11,left,c,'page' if world else 'project')
        add(14,left,b,'clear')
        target = a if world else c
    for i in range(rng.randint(0,6)):
        add(ask_day-2,right,rng.choice([a,b,c,d]))
    query = dict(day=ask_day,view=left,text=rng.choice(['照例做一轮。','老办法，接着来。','帮我把之前那项重做一次。','同样的再跑一次。']))
    ident = key('lifetime',seed,world)
    return dict(id=ident,query=query,cards=cards,history=h),dict(id=ident,scenario=kind,project=domain,
              pair=seed,world=world,target=target,edits=gold,language='mixed' if index==3 else 'zh')


def main():
    t = perf_counter()
    examples,labels = [],[]
    for j,domain in enumerate(DOMAINS):
        for k,kind in enumerate(TYPES):
            for ix in range(2):
                seed = SEED+1009*j+11*k+ix
                prior = None
                for world in (0,1):
                    row,truth = generate(domain,kind,seed,(j+k+ix)%4,world)
                    frozen = (row['cards'],row['query'],[(r['day'],r['view'],r['target']) for r in row['history']])
                    if prior is not None:
                        assert frozen==prior and labels[-1]['target']!=truth['target']
                    prior=frozen
                    examples.append(row)
                    labels.append(truth)
    folder = RUN/'hold'
    write_jobs(examples,labels,folder,SEED,writer=WRITER,script=__file__,protocol='New scope-authored pairs. '
      'Target only changes with the lifetime or applicability of a directive. Exact correct task or a required '
      'clarification. Primary scoped writer vs full direct reader. Controls: short read, .8 recency, prior '
      'lexical rule, no windows, no page priority, treat one-offs as habits. Secondary paired-world success, '
      'wrong task vs excess clarification, lifetime classification, raw token cost. Resample project groups '
      '10000 times with seed 20261215. Synthetic scope, not evidence of prevalence in natural language.')
    save(folder/'build.json',dict(done=now(),seconds=perf_counter()-t,source=sha(Path(__file__)),
         resolver=sha(Path(__file__).parents[2]/'associative_memory/scope_memory.py'),
         score=sha(Path(__file__).with_name('score.py')),dev=sha(RUN/'dev/report.json')))


if __name__=='__main__':
    main()

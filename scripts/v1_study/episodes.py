"""Self-contained matched worlds, with independent latent targets and chronological records."""
from __future__ import annotations
from datetime import datetime,timezone
from random import Random
from time import perf_counter
from pathlib import Path
from collections import Counter
import json,sys
from .common import RUN,DAY,read,sha,save,now,key,receipt

SCENES=('weak','switch','path','drift','scope','uncertain')
NAMES=('Atlas','Birch','Cedar','Dune','Echo','Fern','Glade','Harbor','Iris','Jade',
       'Kestrel','Lagoon','Mist','North','Orbit','Pine','Quill','River','Sol','Terra',
       'Umber','Vale','Willow','Xeno','Yarrow','Zephyr','Acorn','Brook','Comet','Drift',
       'Ember','Flint','Grove','Haven','Ink','June','Kite','Leaf','Mica','Nova','Oak',
       'Pebble','Quartz','Reed','Sage','Tide','Unity','Violet','Wave','Yucca')
SANDBOX=('SampleA','SampleB','SampleC','SampleD','SampleE','SampleF','SampleG','SampleH','SampleI','SampleJ')
TOPICS=(
    ('document review','文档复核','links','链接','headings','标题','assets','资源'),
    ('search evaluation','检索评测','recall','召回','latency','耗时','ranking','排序'),
    ('sound editing','音频制作','vocals','人声','mix','混音','timing','节奏'),
    ('data quality','数据质检','formats','格式','values','数值','coverage','覆盖'),
    ('catalog import','目录导入','titles','书名','prices','价格','images','配图'),
    ('language review','语言审校','names','术语','style','文风','numbers','数字'),
    ('trail report','路线报告','length','距离','slope','坡度','stations','站点'),
    ('archive indexing','档案编目','dates','日期','authors','作者','labels','标签'),
    ('course design','课程设计','slides','课件','schedule','日程','reading','阅读'),
    ('visual analysis','图形分析','colors','颜色','size','尺寸','labels','标注'))
DEV_TOPICS=(
    ('design review','设计审查','layout','布局','contrast','对比度','type','字体'),
    ('app testing','应用测试','startup','启动','offline','离线','settings','设置项'))
STAMPS=('Desk','Board','Window','Card','Sheet','Tray','Panel','Log','List')
ZH_STAMPS=('桌面','白板','窗口','卡片','表格','工作台','面板','记录页','清单')
TAGS=('blue','green','gold','red','black','silver')
ZH_TAGS=('蓝组','青组','金组','红组','墨组','银组')
INTENT=('repeat','repeat','repeat','inspect_failure','status')


def phrases(lang,intent,workers,rng,dev):
    if dev:
        template={
            'repeat':('Carry on with another pass.','按原方案再运行一遍。'),
            'inspect_failure':('Find the reason for the last failed attempt.','帮我查找上一次的失败原因。'),
            'status':('Check progress on this one.','看看它到什么进度了。')}[intent][lang]
    else:
        options={
          'repeat':(('Run our usual job once more.','Let’s repeat that job.','Give the usual one another go.',
                     'Can you rerun it for me?','Same as before, run it again.','Please do the usual run.'),
                    ('再帮我跑一轮。','那就按之前的接着做一次。','还是老办法，再处理一遍。','隔了阵子，麻烦复跑一下。','跟上回一样，重新做一遍。','照平时的做法再来一趟。')),
          'inspect_failure':(('Look up what went wrong last time.','Check the last failure, without trying again.',
                             'Pull up the logs from the most recent failure.','What caused the prior attempt to fail?'),
                            ('上次没跑成是怎么回事？','帮我找一下之前失败那次的记录。','先别重跑，把上次出错的原因查出来。','上回为什么会报错？')),
          'status':(('How far along is it now?','Has the job finished yet?','Tell me its current status.',
                     'Just check progress, please.'),
                    ('上次那项现在什么状态？','进度到哪儿了？','帮我看下那一轮结束了没有。','我只想知道现在进展如何。'))}
        template=rng.choice(options[intent][lang])
    if workers:
        template+=f' This time use {workers} workers.' if not lang else f' 这次并发数调到 {workers}。'
    return template


def directive(code,lang):
    common={
        'L':('Use this as the default on this page from now on.','今后这个页面的常用项就定它了。'),
        'C':('Remove the override for this page.','取消本页单独的偏好设置。'),
        'N':('Only a one-off; keep our usual setting.','只试这一回，平常的设置别动。'),
        'U':('Change to this for a while, but I have not settled how long.','先换成这个一阵子，持续多久还没有定。')}
    if code in common:
        return common[code][lang]
    n=int(code[1:])
    return (f'Use this for this page for {n} days starting today, then revert.',
            f'从今天起只在这一页用它 {n} 天，期满恢复。')[lang]


def world(profile,flip,*,dev):
    """World pairs share IDs, tool state, chronology, and test wording. Only bindings change."""
    seed=(701344 if dev else 913021)+profile*1153
    rng=Random(seed)
    lang=profile%2
    project=(SANDBOX if dev else NAMES)[profile]
    topic=(DEV_TOPICS if dev else TOPICS)[(profile//2)%(len(DEV_TOPICS) if dev else len(TOPICS))]
    subject=topic[lang]
    start=(datetime(2025,1,2,tzinfo=timezone.utc).timestamp()*1000)
    start=int(start)+rng.randrange(150)*DAY
    ids=rng.sample([f'T{i:02d}' for i in range(10,97)],5)
    a,b,c,d,e=ids
    views=rng.sample(ZH_STAMPS if lang else STAMPS,9)
    tags=rng.sample(ZH_TAGS if lang else TAGS,6)
    names=[topic[j+lang] for j in (2,4,6)]+(['主流程','备用流程'] if lang else ['main pipeline','alternate pipeline'])
    roles=['script','source','preset']
    entries=[]
    cards={}
    resources={}
    def add(day,kind,**kw):
        index=len(entries)
        entry=dict(id=f'e{index:03d}',time=start+day*DAY+(index+1)*60000,kind=kind,project=project,**kw)
        entries.append(entry)
        return entry
    def use(day,task,view,context,**kw):
        return add(day,'choice',task=task,view=view,context=context,accepted=True,**kw)
    def setting(day,view,target,code):
        if code.startswith('L') and len(code)>1:
            effect=dict(op='window',scope='page',days=int(code[1:]))
        elif code in ('L','C'):
            effect=dict(op='set' if code=='L' else 'clear',scope='page')
        else:
            effect=dict(op='once' if code=='N' else 'unclear')
        add(day,'scope',task=target,view=view,text=directive(code,lang),**effect)
    for i,t in enumerate(ids):
        title=subject+' '+names[i]
        conf=dict(model=rng.choice(['4B','9B','14B']),workers=rng.choice([2,4,8]),suite='s'+str(rng.randrange(111,999)))
        tool=rng.choice(['prepare','evaluate','preview','validate'])
        required=roles if i>=3 else []
        add(0,'register',task=t,title=title,tool=tool,config=conf,roles=required)
        cards[t]=dict(title=title,tool=tool,config=dict(conf),roles=required,status='ready')
    for role,prefix in zip(roles,('S','D','P')):
        items=[prefix+str(num) for num in rng.sample(range(11,99),2)]
        resources[role]=items
        for ref in items:
            add(0,'resource',ref=ref,role=role,value=ref,title=ref)
    # Each projection is visible only in the earlier workspace.
    # The marginal occurrence count and event type series are identical across the pair.
    cycles=8+profile%3
    pivot=cycles//2
    active_page,paired_page,changing,local,ambiguous=views[:5]
    alias=views[5]
    for i in range(cycles):
        day=1+2*i
        ex=(i==cycles-1 and profile%5==1)
        # Regular page; equal overall task frequencies.
        for j,task in enumerate((a,b)):
            use(day,task,[active_page,alias][j^flip^int(ex)],tags[2])
        # Two tags at one page. The next request switches back, away from the last distractor.
        for j,task in enumerate((b,c)):
            use(day,task,paired_page,tags[j^flip])
        # Two branches swap midstream. Updates on other pages remain useful.
        for j,task in enumerate((a,c)):
            use(day,task,[changing,views[6]][j^flip^int(i>=pivot)],tags[3])
        if i%2==0:
            use(day,b,local,tags[4])
        if profile%4==1:
            use(day,a,ambiguous,tags[5])
            use(day,c,ambiguous,tags[5])
        if profile%4==2 and i<3:
            use(day,c,ambiguous,tags[5])
        # One confirmed link per stage and task per round. Different edges can change independently.
        if i%2==0 or i==cycles-1:
            for stage,role in enumerate(roles):
                prev=[d,e] if stage==0 else resources[roles[stage-1]]
                crossed=int(stage==1 and flip)
                if stage==2 and profile%3==0 and i>=pivot:
                    crossed^=1
                for j,item in enumerate(resources[role]):
                    add(day,'link',source=prev[j^crossed],destination=item,accepted=True)
    last=cycles*2
    # The last active unrelated task is a genuine distractor, not a negative label.
    for i in range(1+profile%3):
        use(last,a,views[8],tags[4])
    gap=(7,14,30,60,90)[(profile//2)%5]
    setting(last+1,local,a,'L')
    mode=(profile//2)%4
    if mode==0:
        setting(last+2,local,b,'L' if flip else 'N')
    elif mode==1:
        setting(last+2,local,b,'L'+str(gap+3 if flip else gap))
    elif mode==2:
        setting(last+2,local,c,'C' if flip else 'N')
    else:
        setting(last+2,local,b,'L' if flip else 'L'+str(max(1,gap-2)))
    # A temporary comparison has no persistent effect.
    use(last+3,b,local,tags[4],once=True)
    if profile%4==2:
        setting(last+3,ambiguous,a,'U')
    if profile%4==3:
        setting(last+3,ambiguous,c,'L2')
        use(last+3,c,ambiguous,tags[5])
    # Record both long-term edits and pre-existing status. Only the journal sees complete client state.
    for j,t in enumerate(ids):
        p=cards[t]
        if j==0:
            p['config']['model']='9B'
            add(last+4,'set_default',task=t,patch={'model':'9B'})
        run='job'+str(rng.randrange(101,999))+'-'+str(j)
        p['error_id']=run
        add(last+4,'run',task=t,run_id=run,status='failed',error='capacity',once=True,override={'model':'27B'})
        failed=j<3 and (profile+j*7)%11==3
        active=j<3 and (profile+j*7)%11==5
        if failed:
            p.update(status='failed',last=run)
        else:
            p['config']['workers']=rng.choice([1,2,4])
            add(last+4,'repair',task=t,run_id=run,patch={'workers':p['config']['workers']})
            p.update(last=run)
            if active:
                add(last+4,'run',task=t,run_id='live-'+run,status='running')
                p.update(status='running',last='live-'+run)
    current=last+4+gap
    true_path={}
    idx=0
    for j,role in enumerate(roles):
        if j==1:
            idx^=flip
        if j==2 and profile%3==0:
            idx^=1
        true_path[role]=resources[role][idx]
    # The hidden outcomes are generated from the latent relationships, not from a memory policy.
    specs=[
        (active_page,tags[2],(a,b)[flip]),(paired_page,tags[0],(b,c)[flip]),
        (views[7],tags[3],d),(changing,tags[3],(c,a)[flip]),(local,tags[4],b if flip else a),
        (ambiguous,tags[5],None)]
    visible=[]
    hidden=[]
    group=key('episode',seed,flip)
    for j,(view,tag,target) in enumerate(specs):
        act='repeat' if j in (2,5) else INTENT[(profile+2*j)%5]
        override= (rng.choice((1,3,6)) if act=='repeat' and (profile+j)%3==0 else None)
        text=phrases(lang,act,override,rng,dev)
        if j==2:
            text=(f'For {d}, ' if not lang else f'请给 {d}，')+text
        q=dict(id=key(group,'probe',j),time=start+current*DAY+7*3600000,project=project,
               view=view,context=tag,text=text,task=d if j==2 else None)
        visible.append(q)
        if target is None:
            plan=dict(action='clarify')
        else:
            card=cards[target]
            if act=='inspect_failure':
                plan=dict(action='inspect',task=target,run_id=card['error_id'])
            elif act=='status':
                plan=dict(action='status',task=target,status=card['status'],run_id=card['last'])
            elif card['status']=='failed':
                plan=dict(action='inspect',task=target,run_id=card['error_id'])
            elif card['status']=='running':
                plan=dict(action='check',task=target,run_id=card['last'])
            else:
                args={**card['config'],**(true_path if j==2 else {})}
                if override is not None:
                    args['workers']=override
                plan=dict(action='propose',task=target,tool=card['tool'],arguments=args)
        hidden.append(dict(id=q['id'],kind=SCENES[j],target=target,intent=act,workers=override,
                     materials=true_path if j==2 else {},plan=plan,days=gap))
    # Decouple input position from group identity. The evaluator joins on opaque keys.
    rng.shuffle(visible)
    return dict(id=group,lang=('en','zh')[lang],events=entries,queries=visible),dict(
                id=group,cluster=profile,world=flip,questions=hidden)


def build(dev):
    t=perf_counter()
    out=RUN/('development' if dev else 'independent')
    cases,refs=[],[]
    for i in range(len(SANDBOX if dev else NAMES)):
        for flip in (0,1):
            case,label=world(i,flip,dev=dev)
            if flip:
                a,b=case,cases[-1]
                assert [{k:v for k,v in q.items() if k!='id'} for q in a['queries']]==[
                       {k:v for k,v in q.items() if k!='id'} for q in b['queries']]
                assert [(e['time'],e['kind'],e.get('task')) for e in a['events']]==[
                       (e['time'],e['kind'],e.get('task')) for e in b['events']]
                assert all(x['target']!=y['target'] or x['materials']!=y['materials']
                           for x,y in zip(label['questions'][:-1],refs[-1]['questions'][:-1]))
            assert max(e['time'] for e in case['events'])<min(q['time'] for q in case['queries'])
            cases.append(case)
            refs.append(label)
    flags=Counter(y['kind'] for r in refs for y in r['questions'])
    assert all(flags[v]==(20 if dev else 100) for v in SCENES)
    assert len(set(q['id'] for c in cases for q in c['queries']))==6*len(cases)
    save(out/'prefixes.json',cases)
    save(out/'answers.json',refs)
    save(out/'dataset.json',dict(done=now(),seconds=perf_counter()-t,code=sha(Path(__file__)),
        histories=len(cases),pairs=len(cases)//2,questions=sum(flags.values()),scenes=flags,
        inputs=sha(out/'prefixes.json'),labels=sha(out/'answers.json'),
        method='Same prefixes with independent questions, not a sequence of answers. Each pair swaps bindings '
          'and the effect of a scope instruction. Candidate order, task chronology and question wording match. '
          'Durations measured in calendar days starting on the day of issue. One-off tests do not set defaults.'))
    print(out.name,flags,round(sum(len(c['events']) for c in cases)/len(cases),2))


if __name__=='__main__':
    assert __debug__
    if sys.argv[1]!='--dev':
        assert sys.argv[1]=='--hold' and (RUN/'protocol.json').is_file()
    build(sys.argv[1]=='--dev')

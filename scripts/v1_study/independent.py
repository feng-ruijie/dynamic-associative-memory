"""Previously unscored 50 matched pairs; exact generator is hashed before simulation."""
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter
from . import challenge, episodes
from .common import RUN,DAY,save,read,now,sha,files

ALT={
   'zh':{'set':'记下来，只要在这个界面操作，今后就以它为准。',
         'once':'就用这一次对照下，先前的习惯不动。',
         'clear':'去掉这个窗口的单独安排，别再保留了。',
         'unclear':'想把这里的常用项换成它一阵，还没决定持续到什么时候。'},
   'en':{'set':'Make it the normal choice whenever I am on this screen, indefinitely.',
         'once':'One check only. Leave all preferences as they were.',
         'clear':'Drop the standing instruction for this screen.',
         'unclear':'Set this here for a while. I have not decided for how long.'}}


def make(profile,world):
    case,answer=challenge.add_distractors(*episodes.world(profile,world,dev=False))
    stress=profile>=25
    answer['distribution']='irregular' if stress else 'regular'
    dropped=[]
    if stress:
        # A paired missing-at-random intervention on usage evidence. Same random mask
        # for both worlds. The unobserved simulated decision is never used to select a row.
        rng=Random(500917+profile*113)
        mask=rng.choice([.10,.20,.30,.40])
        out=[]
        for e in case['events']:
            if e['kind'] in ('choice','link') and not e.get('once') and rng.random()<mask:
                dropped.append(e['id'])
                continue
            if e['kind']=='scope':
                if e['op']=='window':
                    n=e['days']
                    e['text']=(f'Only on this screen, use it for the next {n} days including today.'
                            if case['lang']=='en' else f'在当前页面生效 {n} 天，今天是第一天，期满照旧。')
                else:
                    e['text']=ALT[case['lang']][e['op']]
            out.append(e)
        case['events']=out
        answer['diagnostics'].update(mask_rate=mask,hidden_events=dropped)
    return case,answer


def main():
    t=perf_counter()
    spec=read(RUN/'protocol.json')
    assert all(sha(Path(__file__).resolve().parents[2]/k)==v for k,v in spec['inputs'].items())
    cases,answers=[],[]
    for i in range(50):
        for w in (0,1):
            c,label=make(i,w)
            if w:
                a=cases[-1]
                assert [dict(q,id='') for q in a['queries']]==[dict(q,id='') for q in c['queries']]
                assert [(r.get('task'),r['time'],r['kind']) for r in a['events']]==[
                       (r.get('task'),r['time'],r['kind']) for r in c['events']]
                assert all(x['plan']!=y['plan'] for x,y in zip(answers[-1]['questions'][:-1],label['questions'][:-1]))
            assert max(e['time'] for e in c['events'])<min(q['time'] for q in c['queries'])
            cases.append(c)
            answers.append(label)
    dev=read(RUN/'calibration/prefixes.json')
    assert {c['id'] for c in dev}.isdisjoint(c['id'] for c in cases)
    assert {c['events'][0]['project'] for c in dev}.isdisjoint(c['events'][0]['project'] for c in cases)
    n=Counter(y['kind'] for label in answers for y in label['questions'])
    assert len(n)==6 and set(n.values())=={100}
    out=RUN/'independent'
    save(out/'prefixes.json',cases)
    save(out/'answers.json',answers)
    save(out/'dataset.json',dict(done=now(),seconds=perf_counter()-t,source=sha(Path(__file__)),
         histories=len(cases),pairs=50,n=600,categories=n,
         inputs=sha(out/'prefixes.json'),labels=sha(out/'answers.json'),
         registered=sha(RUN/'protocol.json'),observation='First 25 topics follow the calibration structure. '
         'Last 25 include random losses and new scope wordings. Missing visits never supplied to any system. '
         'Different questions share histories and are correlated. Do not interpret as 600 independent people.'))
    print(n,sha(out/'dataset.json'))


if __name__=='__main__':
    assert __debug__
    main()

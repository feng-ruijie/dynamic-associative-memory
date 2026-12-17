"""Controlled robustness factors applied uniformly to both worlds before any evaluation."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from time import perf_counter
from .common import RUN,DAY,read,sha,save,now,files,key
from . import episodes

DEV='calibration'
TEST='independent'


def add_distractors(sample,label):
    project=sample['id']
    p=label['cluster']
    rng=Random((15707 if sample['events'][0]['project'] in episodes.SANDBOX else 569802)+p)
    days={}
    for e in sample['events']:
        days.setdefault(e['time']//DAY,[]).append(e)
    cycles=[d for d,g in days.items() if sum(e['kind']=='choice' for e in g)>=6]
    # The extra crossover page makes each single tag marginal ambiguous.
    # Occasional exceptions keep exactly the same task order across paired worlds.
    pivot=len(cycles)//2
    shift_extra=(p//2)%3
    noise=sorted(rng.sample(range(1,len(cycles)-1),p%3))
    variant=p%5
    extra='备忘栏' if sample['lang']=='zh' else 'Memo'
    sequence=[]
    for day,events in sorted(days.items()):
        for e in events:
            if e['kind']!='choice' or e.get('once'):
                continue
            if 'context' not in e:
                raise ValueError('Missing cue')
        if day in cycles:
            i=cycles.index(day)
            use=[e for e in events if e['kind']=='choice']
            if i in noise:
                use[0]['view'],use[1]['view']=use[1]['view'],use[0]['view']
            if pivot<=i<pivot+shift_extra:
                use[4]['view'],use[5]['view']=use[5]['view'],use[4]['view']
            cross=[dict(use[2],view=extra,context=use[3]['context']),
                   dict(use[3],view=extra,context=use[2]['context'])]
            if i in noise and variant in (1,4):
                use[2]['context'],use[3]['context']=use[3]['context'],use[2]['context']
            events.extend(cross)
            links=[e for e in events if e['kind']=='link']
            # Corrupt only observations, never the latent next choice or the labels.
            if links and ((variant==2 and i==len(cycles)-1) or (variant==1 and i==0)):
                j=(p//5)%3
                x,y=links[j*2:j*2+2]
                x['source'],y['source']=y['source'],x['source']
                if variant==2 and p%2==0:
                    events.extend([dict(e) for _ in range(4) for e in (x,y)])
            if variant==3 and i==0:
                # Sparse early observation: retain a gap in the relationship log.
                events[:]=[e for e in events if e['kind']!='link']
            if variant==4 and i==len(cycles)-2:
                events.extend([dict(use[1]) for _ in range(5)])
        for j,e in enumerate(events):
            e.update(id=f'v{len(sequence):04d}',time=day*DAY+(j+1)*60000)
            sequence.append(e)
    sample['events']=sequence
    label['diagnostics']=dict(variant=variant,exceptions=noise,late_change_days=shift_extra,cycles=len(cycles))
    return sample,label


def build(stage):
    dev=stage==DEV
    assert dev or stage==TEST and (RUN/'protocol.json').exists()
    t=perf_counter()
    out=RUN/stage
    records,labels=[],[]
    for profile in range(len(episodes.SANDBOX if dev else episodes.NAMES)):
        for world in (0,1):
            item,ref=add_distractors(*episodes.world(profile,world,dev=dev))
            if world:
                first=records[-1]
                assert [dict(q,id='') for q in first['queries']]==[dict(q,id='') for q in item['queries']]
                assert [(r['task'] if 'task' in r else None,r['time'],r['kind']) for r in first['events']]==[
                        (r.get('task'),r['time'],r['kind']) for r in item['events']]
                assert all(a['plan']!=b['plan'] for a,b in zip(labels[-1]['questions'][:-1],ref['questions'][:-1]))
            assert max(e['time'] for e in item['events'])<min(q['time'] for q in item['queries'])
            records.append(item)
            labels.append(ref)
    categories=Counter(r['kind'] for ref in labels for r in ref['questions'])
    assert all(categories[c]==(20 if dev else 100) for c in episodes.SCENES)
    if not dev:
        dev_ids={c['id'] for c in read(RUN/DEV/'prefixes.json')}
        assert not dev_ids&{c['id'] for c in records}
    save(out/'prefixes.json',records)
    save(out/'answers.json',labels)
    save(out/'dataset.json',dict(done=now(),seconds=perf_counter()-t,source=files([Path(__file__),Path(episodes.__file__)]),
         histories=len(labels),pairs=len(labels)//2,n=sum(categories.values()),categories=categories,
         inputs=sha(out/'prefixes.json'),labels=sha(out/'answers.json'),
         handoff='The initial 120 development questions were enriched with ambiguity, noisy observations, '
          'varying phase shifts and recurrences. The initial set, recalibration, and pilot are not independent '
          'test samples. The final 600 are a distinct project, seed and utterance split. '
          'No time or selection labels are input features. Test traces are synthetic and paired.'))
    print(stage,len(records),sum(categories.values()),sum(len(c['events']) for c in records))


if __name__=='__main__':
    import sys
    build(sys.argv[1])

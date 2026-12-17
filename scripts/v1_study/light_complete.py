"""Separate ingestion-sensitivity arm. Always keep both segment lists on the final flush."""
from pathlib import Path
from collections import defaultdict,deque,Counter
import json,sys
import light
from batch import now,store,load,digest,fingerprint,append,generate

_original_plan=light.plan


def preserving(case,api,work):
    def configure(*args):
        mem=api[3](*args)
        buffer=mem.senmem_buffer_manager
        add=buffer.add_messages
        cut=buffer.cut_with_segmenter
        emitted=[]
        def extend(*args,**kwargs):
            result=add(*args,**kwargs)
            emitted[:] = result
            return result
        def retain(segmenter,text_embedder,force_segment=False):
            tail=cut(segmenter,text_embedder,force_segment)
            return list(emitted)+tail if force_segment else tail
        buffer.add_messages=extend
        buffer.cut_with_segmenter=retain
        return mem
    return _original_plan(case,(*api[:3],configure,api[4]),work)


def shared_runner(original):
    def run(model,tok,jobs,work,phase,**kw):
        source=original/work.name
        mapping=defaultdict(deque)
        previous=load(source/(phase+'.requests.json'))
        raw=source/(phase+'.jsonl')
        rows={}
        if raw.exists():
            assert digest(raw)==load(source/(phase+'.receipt.json'))['raw']
            for line in raw.open():
                for r in json.loads(line)['rows']:
                    rows[r['key']]=r
        assert len(previous)==len(rows)
        for e in previous:
            identity=(e['key'].split('-')[0],fingerprint(e['messages']))
            assert rows[e['key']]['hash']==identity[1]
            mapping[identity].append(rows[e['key']])
        reused={}
        fresh=[]
        for j in jobs:
            k=(j['key'].split('-')[0],fingerprint(j['messages']))
            if mapping[k]:
                before=mapping[k].popleft()
                reused[j['key']]=dict(before,key=j['key'],original=before['key'])
            else:
                fresh.append(j)
        print(now(),work.name,phase,'reused',len(reused),'new',len(fresh),flush=True)
        created=generate(model,tok,fresh,work,phase+'-extra',**kw)
        combined={**reused,**created}
        assert len(combined)==len(jobs)
        store(work/(phase+'.requests.json'),jobs)
        stats=load(work/(phase+'-extra.receipt.json'))
        report=work/(phase+'.receipt.json')
        if not report.exists():
            store(report,dict(phase=phase,requests=digest(work/(phase+'.requests.json')),
                  calls=len(combined),reused=len(reused),fresh=len(created),
                  input_tokens=sum(r['input_tokens'] for r in combined.values()),
                  output_tokens=sum(r['output_tokens'] for r in combined.values()),
                  max_output=max((r['output_tokens'] for r in combined.values()),default=0),
                  caps=sum(r['finish']=='length' for r in combined.values()),generated=stats,
                  reused_keys={k:r['original'] for k,r in reused.items()},api_cny=0))
        return combined
    return run


if __name__=='__main__':
    assert __debug__
    root=Path(sys.argv[1]).resolve()
    cfg=load(root/'light.lock.json')
    prior=root.parent/cfg['comparison']['folder']
    assert digest(prior/'diaries.json')==digest(root/'diaries.json')
    original=load(prior/'light.lock.json')
    assert original['config']==cfg['config'] and digest(prior/'light.lock.json')==cfg['comparison']['baseline']
    assert digest(prior/'light.py')==digest(root/'light.py')
    assert (prior/'finished.json').exists()
    light.plan=preserving
    light.generate=shared_runner(prior)
    light.run(root)

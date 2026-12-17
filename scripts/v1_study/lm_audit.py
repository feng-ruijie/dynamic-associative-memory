"""Audit raw native LightMem outputs, changed-input replay, storage and retrieval provenance."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json,sys,tarfile
from .common import RUN,ROOT,SRC,read,save,receipt,now,sha
from .batch import fingerprint

class Logs:
    def __init__(self,path):
        self.path=path
        self.data={}
        self.hashes={}
        with tarfile.open(path/'archived.tar.gz','r:gz') as archive:
            for f in archive:
                if f.isdir():
                    continue
                assert f.isfile() and not f.name.startswith('/') and '..' not in Path(f.name).parts
                assert f.name not in self.hashes
                stream=archive.extractfile(f)
                raw=stream.read()
                self.hashes[f.name]=sha256(raw).hexdigest()
                if f.name.endswith(('.json','.jsonl','.exit','.log')):
                    self.data[f.name]=raw
        assert self.data['light.exit'].strip()==b'0'
        self.lock=read(path/'light.lock.json')
        assert self.lock['input']==sha(path/'diaries.json')
        assert all(sha(SRC/f)==v for f,v in self.lock['scripts'].items())
        self.finished=self.get('finished.json')
        assert self.finished['lock']==sha(path/'light.lock.json')

    def get(self,name):
        return json.loads(self.data[name])

    def numeric(self,part,phase):
        prefix=part+'/'+phase
        jobs=self.get(prefix+'.requests.json')
        info=self.get(prefix+'.receipt.json')
        assert info['requests']==self.hashes[prefix+'.requests.json']
        assert info['raw']==self.hashes.get(prefix+'.jsonl')
        bykey={}
        groups=[]
        for line in self.data.get(prefix+'.jsonl',b'').splitlines():
            record=json.loads(line)
            assert record['requests']==info['requests']
            assert record['width']+record['limit']<=info['context']
            groups.append(record['seconds'])
            for row in record['rows']:
                assert row['key'] not in bykey
                assert len(row['raw_ids'])==row['output_tokens']<=record['limit']
                assert row['input_tokens']<=record['width']
                bykey[row['key']]=row
        assert len(jobs)==len(bykey)==info['calls']
        assert all(fingerprint(job['messages'])==bykey[job['key']]['hash'] for job in jobs)
        assert all(sum(r[k] for r in bykey.values())==info[k] for k in ('input_tokens','output_tokens'))
        assert sum(v['finish']=='length' for v in bykey.values())==info['caps']
        assert abs(sum(groups)-info['generation_seconds'])<1e-4
        return bykey,info

    def verify_calls(self,part,phase,baseline):
        name=part+'/'+phase
        if not baseline:
            return self.numeric(part,phase)
        jobs=self.get(name+'.requests.json')
        rec=self.get(name+'.receipt.json')
        match,prior=baseline.numeric(part,phase)
        rows,actual=self.numeric(part,phase+'-extra')
        assert actual==rec['generated']
        assert rec['requests']==self.hashes[name+'.requests.json']
        reused=rec['reused_keys']
        assert len(reused)==len(set(reused.values()))
        for new,old in reused.items():
            assert new.split('-')[0]==old.split('-')[0]
            assert new not in rows
            rows[new]=match[old]
        assert len(jobs)==len(rows)==rec['calls']
        for item in jobs:
            assert rows[item['key']]['hash']==fingerprint(item['messages'])
        assert all(sum(r[k] for r in rows.values())==rec[k] for k in ('input_tokens','output_tokens'))
        return rows,actual


def audit(name):
    start=perf_counter()
    folder=RUN/name
    data=Logs(folder)
    cfg=data.lock
    other=None
    if cfg.get('comparison'):
        other=Logs(RUN/cfg['comparison']['folder'])
        assert other.lock['input']==cfg['input'] and other.lock['config']==cfg['config']
    histories={c['id']:c for c in read(folder/'diaries.json')}
    count=Counter()
    details=[]
    notes={}
    logical=Counter()
    physical=Counter()
    for block in data.finished['parts']:
        part=block['name']
        assert block==data.get(part+'/complete.json')
        for phase in ('extract','update'):
            validated,added=data.verify_calls(part,phase,other)
            original=block[phase]
            assert original==data.get(part+'/'+phase+'.receipt.json')
            for key in ('calls','caps','input_tokens','output_tokens'):
                logical[key]+=original[key]
                physical[key]+=added[key]
            logical[phase]+=len(validated)
            physical[phase]+=added['calls']
            physical['seconds_generating']+=added['generation_seconds']
        for row in block['projects']:
            k=row['id']
            prefix=part+'/'+k
            inputs=histories[k]
            plan=data.get(prefix+'.plan.json')
            pre=data.get(prefix+'.pre.json')
            post=data.get(prefix+'.post.json')
            assert len(pre['entries'])==row['pre'] and len(post['entries'])==row['post']
            assert len(pre['updates'])==row['updates']
            assert plan['turns']==len(inputs['history'])
            stamps={r['stamp'][:10] for r in inputs['history']}
            seen=Counter()
            for group in plan['groups']:
                times=group['convert']['timestamps_list']
                for ids in group['convert']['valid_source_ids']:
                    for i in ids:
                        seen[times[2*i][:10]]+=1
            assert set(seen)<=stamps
            items={str(r['id']):r['payload'] for r in post['entries']}
            assert len(items)==len(post['entries'])
            assert set(items)<=set(str(e['id']) for e in pre['entries'])
            assert len(post['queries'])==len(inputs['questions'])
            times=[]
            for query,request in zip(post['queries'],inputs['questions'],strict=True):
                assert query['id']==request['id'] and query['id'] not in notes
                hits=query['found']
                assert len(hits)<=min(len(items),cfg['config']['top'])
                assert all(hits[j]['score']>=hits[j+1]['score'] for j in range(len(hits)-1))
                assert len({r['id'] for r in hits})==len(hits)
                assert all(items[r['id']]==r['payload'] for r in hits)
                notes[query['id']]=hits
                times.append(query['seconds'])
                count['empty_reads']+=int(not hits)
            count.update(histories=1,days=len(stamps),entered=len(seen),not_entered=len(stamps-set(seen)),
                         affected=int(set(seen)!=stamps),repeated_source_days=sum(max(0,a-1) for a in seen.values()),
                         pre=row['pre'],post=row['post'],empty_extractions=row['empty'],queries=len(post['queries']),
                         empty_collections=int(not items),seconds_segment=plan['seconds'],seconds_insert=pre['seconds'],
                         seconds_update=post['update_seconds'],seconds_search=sum(times))
            details.append(dict(**row,days=len(stamps),missing=sorted(stamps-set(seen)),article=part,
                          input_sha=data.hashes[prefix+'.plan.json'],output_sha=data.hashes[prefix+'.post.json']))
    assert len(notes)==cfg['questions'] and count['histories']==cfg['n']
    assert logical['calls']==data.finished['gpu_calls']
    save(folder/'found.json',notes)
    save(folder/'index.json',details)
    save(folder/'archive-hashes.json',data.hashes)
    summary=dict(done=now(),seconds=perf_counter()-start,script=sha(Path(__file__)),
             archive=sha(folder/'archived.tar.gz'),outputs=sha(folder/'found.json'),
             statistics=count,logical=logical,physical=physical,configuration=data.get('configuration.json'),
             environment=data.get('environment.json'),elapsed=data.finished['seconds'],protocol=cfg,
             note='Entered counts distinct diary dates in the final extraction requests, before the writer '
               'responds. Logical counts include exact same-input reuse. No invalid outputs were corrected.')
    receipt(folder/'audit.json',summary)
    print(name,dict(count),dict(physical),flush=True)


if __name__=='__main__':
    assert __debug__
    for stage in sys.argv[1:]:
        audit(stage)

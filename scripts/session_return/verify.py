"""Check chronological isolation and recompute every prediction before joining decisions."""
import json
from collections import Counter,defaultdict
from time import perf_counter
from pathlib import Path

import numpy as np

from . import corpus,predict,features
from .corpus import ROOT,RUN,read,save,sha,now,DAY
from associative_memory import session_recall as sr

FIXED='0c7d9d112b4ebf420fa4ceda7147932d7377c4ff2a8bbc1fd261ed5e714211c3'


def main():
    start=perf_counter()
    assert sha(RUN/'locked.json')==FIXED
    lock=read(RUN/'locked.json')
    assert sha(RUN/'split.json')==lock['dataset']
    assert lock['features']==list(sr.ALL) and lock['code']==sha(Path(sr.__file__))
    assert read(RUN/'split.json')['script']==sha(Path(corpus.__file__))
    assert read(RUN/'hold.features.json')['code']==sha(Path(features.__file__))
    for f,h in lock['hashes'].items():
        p=Path(__file__).with_name(f) if f.endswith('.py') else RUN/f
        assert sha(p)==h
    assert all(sha(RUN/f)==v for f,v in lock['development_fits'].items())
    done=read(RUN/'done.json')
    assert (RUN/'predict.exit').read_text().strip()=='0' and done['lock']==FIXED
    assert sha(RUN/'predictions.npy')==done['predictions']
    assert done['time']>lock['registered']
    a,names=predict.inference(RUN,lock)
    b=np.load(RUN/'predictions.npy',allow_pickle=False)
    assert names==done['agents'] and np.array_equal(a,b)
    repos=set();users=set()
    for key in ('dev','hold'):
        group=read(RUN/'split.json')['groups'][key]
        src=RUN/f'{key}.history.jsonl'
        assert sha(src)==group['sha256']
        check=read(RUN/f'{key}.features.json')
        assert check['inputs']==group['sha256'] and check['features']==sha(RUN/f'{key}.design.npz')
        assert check['evaluation']==sha(RUN/f'{key}.evaluation.json')
        labels=read(RUN/f'{key}.evaluation.json')
        i=0
        for line in src.open(encoding='utf8'):
            block=json.loads(line)
            if key=='dev':
                repos.add(block['repo'])
                users.add(block['actor'])
            else:
                assert block['repo'] not in repos and block['actor'] not in users
            cases=list(corpus.examples(block['history']))
            for step,(tick,task,channel,words,roster,history) in enumerate(cases):
                assert all(e[0]<tick and tick-e[0]<=30*DAY for e in history)
                r=labels[i];i+=1
                assert block['repo']==r['repo'] and block['actor']==r['user']
                assert r['tick']==tick and r['n_terms']==len(words) and r['channel']==channel
                assert r['choices']==len(roster) and r['answer']==roster.index(task)
                assert r['terminal']==(step+1==len(cases))
                assert r['switched']==(roster[0]!=task)
                assert r['gap']==tick-max(e[0] for e in history if task==e[2])
        assert len(labels)==i==group['counts']['n']
        print(key,i,'verified',flush=True)
    assert a.shape[0]==i==done['rows']
    report=dict(done=now(),elapsed=perf_counter()-start,lock=FIXED,results=sha(RUN/'predictions.npy'),
                audit=sha(Path(__file__)),program=sha(Path(predict.__file__)),rows=len(a),methods=names,
                overlap_users=0,overlap_repositories=0,strict_timestamp=True)
    dest=RUN/'verified.json'
    if dest.exists():
        old=read(dest)
        for k in ('elapsed','done'):
            report[k]=old[k]
    save(dest,report)
    print('all predictions identical',report['elapsed'])


if __name__=='__main__':
    assert __debug__
    main()

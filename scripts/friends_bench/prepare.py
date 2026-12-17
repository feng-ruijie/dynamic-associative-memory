"""Freeze unfiltered MemoryBench-Full Friends inputs. Only the grading stage reads test labels."""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import lzma
import random
import re
import sys

import pyarrow as pa

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/memorybench-study-20261214'
OUT=ROOT/'runs/memorybench-friends-4b-20261214'
NAME='DialSim-friends'
COMMIT='ff445ac92148b04d6ba15f16a267239838de1ee8'


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def save(file,obj):
    data=(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if file.exists():
        assert file.read_bytes()==data, file
    else:
        with file.open('xb') as f:
            f.write(data)


def source(path):
    metadata=read(BASE/'meta-full.json')
    assert metadata['sha']==COMMIT
    item=next(x for x in metadata['siblings'] if x['rfilename']==path)
    file=BASE/'full'/path
    if 'lfs' in item:
        assert digest(file)==item['lfs']['sha256']
    else:
        from hashlib import sha1
        b=file.read_bytes()
        assert sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==item['blobId']
    return file


def arrow(split):
    return source(f'dataset/{NAME}/{split}/data-00000-of-00001.arrow')


def open_rows(split,columns):
    return pa.ipc.open_stream(str(arrow(split))).read_all().select(columns).to_pylist()


def qbody(prompt):
    return prompt.rsplit('[Question]',1)[1].split('[Answer]')[0].strip()


def get_rows():
    train=open_rows('train',['test_idx','input_prompt','dialog_embedder','implicit_feedback_embedder'])
    test=open_rows('test',['test_idx','input_prompt'])
    assert len(train)==239 and len(test)==61 and len({x['test_idx'] for x in train+test})==300
    result=[]
    for r in train:
        dialog=json.loads(r['dialog_embedder'])
        f=json.loads(r['implicit_feedback_embedder'])[0]
        assert dialog[0]['role']=='user' and f['round']==1 and f['satisfaction_score'] in [3,9]
        points=re.findall(r'(?m)^[^\n]+?Session #(\d+) Turn (\d+)\r?$',dialog[0]['content'])
        assert len(points)==len(set(points))==5
        result.append(dict(id=r['test_idx'],question=r['input_prompt'],shown=[f'D{a}:{b}' for a,b in points],
                           first_score=f['satisfaction_score'],source_hash=sha256(r['dialog_embedder'].encode()).hexdigest()))
    random.Random(42).shuffle(result)
    return result,test


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    corpus=source('corpus/'+NAME+'.txt')
    if not (OUT/'corpus.txt.xz').exists():
        (OUT/'corpus.txt.xz').write_bytes(lzma.compress(corpus.read_bytes()))
    assert lzma.decompress((OUT/'corpus.txt.xz').read_bytes())==corpus.read_bytes()
    train,test=get_rows()
    save(OUT/'train.json',train)
    save(OUT/'test.json',test)
    keys={qbody(q['question']) for q in train}
    spec=dict(dataset='THUIR/MemoryBench-Full',revision=COMMIT,subset=NAME,train=239,test=61,
              row_filter=None,order='shuffle 42 from original Arrow order, retain every ID once',
              overlap_test_rows=sum(qbody(r['input_prompt']) in keys for r in test),unique_train_bodies=len(keys),
              unique_test_bodies=len({qbody(r['input_prompt']) for r in test}),
              source_files={f.relative_to(ROOT).as_posix():digest(f) for f in [corpus,arrow('train'),arrow('test')]},
              stage_inputs={k:digest(OUT/k) for k in ['corpus.txt.xz','train.json','test.json']},
              snapshots=[0,32,64,96,100,127,160,200,239],
              arms=['static','usage','shuffled','frequency','positive'],
              primary='usage vs static, accuracy across all 61 test rows at step 239. All earlier snapshots are descriptive.',
              reader='Qwen3.5-4B BF16 greedy no thinking. Same raw response only when test ID and prompt match.',
              judge='DialSim exact match then anonymous Qwen3.5-4B BF16 self-evaluation with original prompt; '
                    'no paid API, first reply, unrecognized verdict counts wrong and is reported separately.',
              design='Custom controlled retrieval ablation on official splits. Every arm reads the same raw source turns. '
                     'Training uses all 239 first retrieval sets recorded by Embed-M. Usage is co-display, '
                     'positive restricts updates to first simulated score 9 while retaining all steps. '
                     'A control rewires endpoints, another rewards node frequency. Never ingest answer transcripts '
                     'or labels into retrieval. Test reads frozen snapshots; no test writes. '
                     'Complete corpus as in MemoryBench. Preserve 788 sessions including blank line at 203. '
                     'This is not chronological online prediction or the full official dialog-memory baseline.',
              config=dict(seed_k=10,top_k=5,context_tokens=2000,context_bytes=16000,
                          beta_usage=.25,learning_rate=.1,retention=.98,max_weight=1.,degree_cap=5,
                          shuffle_seed=20261214,shuffle_attempts=500,answer_output_limit=2048,
                          judge_output_limit=1024,window=16000))
    save(OUT/'protocol.json',spec)
    print(spec['stage_inputs'],spec['overlap_test_rows'])


def grading():
    assert read(OUT/'answers-sealed.json')['answers']==digest(OUT/'answers.jsonl')
    labels=open_rows('test',['test_idx','info'])
    refs={str(r['test_idx']):json.loads(r['info'])['golden_answer'] for r in labels}
    assert len(refs)==61 and all(isinstance(v,str) for v in refs.values())
    scorer=BASE/'github/src/dataset/DialSim.py'
    module=ast.parse(scorer.read_text(encoding='utf8'))
    rubric={s.targets[0].id:ast.literal_eval(s.value) for s in module.body if isinstance(s,ast.Assign)
            and s.targets[0].id in ('SYS_PROMPT','USER_PROMPT')}
    assert len(rubric)==2
    save(OUT/'grade-input.json',dict(answers=digest(OUT/'answers.jsonl'),refs=refs,
                                    rubric=rubric,scorer=digest(scorer)))


if __name__=='__main__':
    assert __debug__
    {'prepare':prepare,'grading':grading}[sys.argv[1]]()

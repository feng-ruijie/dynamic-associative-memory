"""Independent 27B grading of frozen responses, preserving identical prior ballots."""
import sys,json
from random import Random
from time import perf_counter
if __package__:
    from .common import *
    from scripts.friends_bench import infer,audit_judge
else:
    from common import *
    import infer,audit_judge


def messages(q,ref,pred,rubric):
    user=rubric['USER_PROMPT'].replace('<<<QUESTION>>>',q).replace(
        '<<<TRUEANSWER>>>',ref).replace('<<<PREDICTION>>>',pred)
    return dict(official=[dict(role='system',content=rubric['SYS_PROMPT']),dict(role='user',content=user)],
                strict=[dict(role='system',content=audit_judge.STRICT),dict(role='user',content=json.dumps(
                       dict(question=question(q),reference=ref,candidate=pred),ensure_ascii=False))])


def tasks(root,case,ns):
    prior=root.parent/'memorybench-friends-4b-20261214'
    folder=root/case
    freeze=read(folder/'answered.json')
    assert all(digest(folder/k)==v for k,v in freeze['hashes'].items())
    grade=read(prior/'grade-input.json')
    refs=grade['refs'] if ns=='friends' else read(folder/'refs.json')
    q={str(r['test_idx']):r['input_prompt'] for r in read(root/(ns+'.test.json'))}
    assert set(q)==set(refs)
    archive={}
    if ns=='friends':
        for batch in infer.lines(prior/'audit-27b.jsonl'):
            for row in batch['rows']:
                archive[row['key']]=row
    jobs={}
    used={}
    mapping={}
    for k,a in read(folder/'complete.json').items():
        idx=k.split(':')[0]
        pred=a['text']
        mapping[k]={}
        for mode,task in messages(q[idx],refs[idx],pred,grade['rubric']).items():
            name=mode+'/'+idx+':'+sha256(pred.encode()).hexdigest()
            if name in archive:
                assert task==archive[name]['messages']
                used[name]=archive[name]
            elif infer.exact(pred,refs[idx]):
                name='exact'
            else:
                jobs[name]=dict(key=name,messages=task)
            mapping[k][mode]=name
    queue=list(jobs.values())
    Random(20261214).shuffle(queue)
    return queue,used,mapping


def run(root,parts):
    import usage_bf16_build as backend
    start=perf_counter()
    old=root.parent/'memorybench-friends-4b-20261214'
    assert (old/'27b.exit').read_text().strip()=='0'
    pending={}
    for item in parts:
        case,ns=item.split('/')
        folder=root/case
        jobs,used,mapping=tasks(root,case,ns)
        write(folder/'grade-lock.json',dict(time=now(),jobs=len(jobs),cached=len(used),
              answered=digest(folder/'answered.json'),code=digest(Path(__file__))))
        print(case,'new',len(jobs),'cached',len(used),flush=True)
        pending[case]=(jobs,used,mapping)
    model,tok,info=backend.load('Qwen3.8-27B')
    info.update(load_seconds=perf_counter()-start,thinking=False,greedy=True,api_calls=0)
    for case,(jobs,used,mapping) in pending.items():
        folder=root/case
        t=perf_counter()
        infer.generate(folder,model,tok,jobs,'judge27',1024,8)
        rows={r['key']:r for b in infer.lines(folder/'judge27.jsonl') for r in b['rows']}
        assert len(rows)==len(jobs) and rows.keys().isdisjoint(used)
        rows.update(used)
        ballots={k:{mode:True if name=='exact' else infer.parse(rows[name]['text'])
                    for mode,name in m.items()} for k,m in mapping.items()}
        write(folder/'verdict.json',ballots)
        write(folder/'graded.json',dict(finished=now(),seconds=perf_counter()-t,model=info,
              hashes={f:digest(folder/f) for f in ['answered.json','judge27.jsonl','verdict.json','grade-lock.json']}))
        print('finished',case,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2:])

"""Shared on-device reader. All answer requests sealed before label access."""
from common import *
from time import perf_counter
import sys
import usage_bf16_build as backend
import infer


def execute(root,folders):
    start=perf_counter()
    model,tok,info=backend.load(backend.LLM)
    info.update(load_seconds=perf_counter()-start,thinking=False,greedy=True,api_calls=0)
    for case in folders:
        t=perf_counter()
        folder=root/case
        sealed=read(folder/'sealed.json')
        assert all(digest(folder/k)==h for k,h in sealed['hashes'].items())
        pending=read(folder/'pending.json')
        infer.generate(folder,model,tok,pending,'answers',2048,12)
        generated=[r for b in infer.lines(folder/'answers.jsonl') for r in b['rows']]
        complete={r['key']:r for r in generated}
        used=read(folder/'reused.json')
        assert complete.keys().isdisjoint(used)
        complete.update(used)
        assert all(r['messages']==complete[r['key']]['messages'] for r in read(folder/'requests.json'))
        assert len(complete)==len(read(folder/'requests.json'))
        write(folder/'complete.json',complete)
        write(folder/'answered.json',dict(time=now(),model=info,jobs=len(pending),seconds=perf_counter()-t,
             hashes={k:digest(folder/k) for k in ['sealed.json','answers.jsonl','complete.json','reused.json']},
             code=digest(Path(__file__))))
        print('FROZEN',case,len(complete),len(used),len(pending),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2:])

"""Sample future choice under nonuniform workflows. No choice is derived from a policy output."""
from pathlib import Path
from random import Random
from hashlib import sha256
from time import perf_counter
import gzip,json
from associative_memory import binding_confidence, episode_change, context_binding, task_resume, session_recall
from associative_memory import return_policy, contextual_usage
from .confidence import DEST
from .fit import read,save,sha,now

N = 1800
SEED = 32191189
REGIMES = ('steady','branch','task','holiday','new_role','recovery','sparse','erratic')


def draw(seed,kind):
    # Workspace identities only couple matched stress conditions for analysis.
    # Activity is uneven, sampling cue combinations with replacement over time.
    rng = Random(seed)
    n = rng.choice([2,3,4,5])
    tasks = sorted(rng.sample(list('abcdefghijklm'),n))
    views = list(range(rng.randint(2,4)))
    tags = list(range(rng.randint(2,4)))
    focus = rng.choice(views),rng.choice(tags)
    pattern = rng.choice(('view','tag','pair','desk'))
    A = rng.sample(range(n),n)
    B = rng.sample(range(n),n)
    C = {(v,c):rng.randrange(n) for v in views for c in tags}
    def mapping(v,c):
        return {'view':A[v%n],'tag':B[c%n],'pair':A[(v+c)%n],'desk':C[v,c]}[pattern]
    shift = rng.randint(1,n-1)
    horizon = rng.randint(18,36)
    pivot = horizon-rng.randint(3,10)
    first = 1 if kind!='sparse' else horizon-rng.randint(1,5)
    # Keep the actual outcome stochastic even when the underlying habit is stable.
    mismatch = rng.uniform(.04,.24)
    def sample(day,v,c):
        answer = mapping(v,c)
        if day>pivot:
            if (kind=='new_role' or (kind=='branch' and v==focus[0])
                    or (kind=='task' and (v,c)==focus)
                    or (kind=='recovery' and day<=horizon-2)):
                answer = (answer+shift)%n
            if kind=='holiday' and day<=horizon:
                return rng.randrange(n)
        if kind=='erratic':
            return rng.randrange(n)
        if rng.random()<mismatch:
            answer = (answer+rng.randint(1,n-1))%n
        return answer
    visited = []
    for day in range(first,horizon+1):
        if rng.random()<.15:
            continue
        v,c = rng.choice(views),rng.choice(tags)
        for j in range(rng.randint(2,9)):
            if rng.random()<.55:
                v = rng.choice(views)
            if rng.random()<.45:
                c = rng.choice(tags)
            if rng.random()<.22:
                v,c = focus
            task = tasks[sample(day,v,c)]
            copies = rng.choice((1,1,1,2,3))
            visited.extend([[day,task,str(v),str(c)]]*copies)
    target = tasks[sample(horizon+1,*focus)]
    key = sha256(f'activity:{seed}:{kind}'.encode()).hexdigest()[:20]
    return dict(id=key,tasks=tasks,view=str(focus[0]),context=str(focus[1]),history=visited),dict(
        id=key,cluster=seed,kind=kind,target=target,pattern=pattern,n=n,default_error=mismatch,events=len(visited))


def main():
    start = perf_counter()
    examples = []
    labels = []
    for seed in range(SEED,SEED+N):
        for kind in REGIMES:
            event,truth = draw(seed,kind)
            examples.append(event)
            labels.append(truth)
    Random(SEED+12).shuffle(examples)
    with gzip.open(DEST/'requests.gz','xt',encoding='utf8',compresslevel=4) as f:
        for event in examples:
            f.write(json.dumps(event,separators=(',',':'))+'\n')
    save(DEST/'labels.json',labels)
    files = [Path(m.__file__) for m in (binding_confidence,episode_change,context_binding,
              task_resume,session_recall,return_policy,contextual_usage)]
    files.extend([Path(__file__).with_name('infer_confidence.py'),DEST/'models.json',DEST/'requests.gz'])
    assert sha(DEST/'models.json')==read(DEST/'fit.json')['models']
    spec = dict(inputs={p.name:sha(p) for p in files},labels=sha(DEST/'labels.json'),profiles=N,
        regimes=REGIMES,n=len(labels),seed=SEED,done=now(),seconds=perf_counter()-start,
        source=sha(Path(__file__)),fit=sha(DEST/'fit.json'),wrong_cost=5,ask_cost=1,
        primary='Mean cost on all previously unseen simulated future choices, complete vs original change rule '
                'and always clarify. 5 per wrong, 1 per ask, no charge for correct. Matched profile bootstrap '
                '10000 draws seed 20261215. No ideal oracle label of ask. Target is the sampled next task.',
        controls='Same learners on reduced features, latest joint task, most frequent joint task, fixed '
                 'association, transient hypothesis, all ask, shuffled task-to-cue assignment. '
                 'Also report forced preference recovery, selective coverage, error rate and calibration.',
        limits='Independent generator and seeds; stochastic choices with hidden changes. Simulation, no LLM, '
               'no validation on human preference feedback. Conditions equally represented, not base rates.')
    save(DEST/'lock.json',spec)
    print(len(labels),sha(DEST/'lock.json'),(DEST/'requests.gz').stat().st_size)


if __name__=='__main__':
    main()

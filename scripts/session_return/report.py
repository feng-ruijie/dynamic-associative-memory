"""Report frozen retrieval decisions; no training on these records."""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from .corpus import ROOT, RUN, DAY, save, sha, now, read
from .verify import FIXED
from associative_memory import session_recall as sr
import numpy as np

DEST=ROOT/'benchmarks/reproduction/experiments/agent-session-return-20261215.json'


def ci(records,delta,cluster):
    groups=defaultdict(list)
    for r,v in zip(records,delta,strict=True):
        groups[r[cluster]].append(v)
    totals=np.array([np.sum(v) for v in groups.values()],dtype=float)
    amount=np.array([len(v) for v in groups.values()],dtype=float)
    rng=np.random.default_rng(20261215)
    vals=[]
    for _ in range(100):
        sample=rng.integers(0,len(groups),size=(100,len(groups)))
        vals.extend((totals[sample].sum(axis=1)/amount[sample].sum(axis=1)).tolist())
    return dict(clusters=len(groups),interval_points=(100*np.percentile(vals,[2.5,97.5])).tolist())


def report():
    start=perf_counter()
    plan=read(RUN/'locked.json')
    validation=read(RUN/'verified.json')
    assert validation['lock']==sha(RUN/'locked.json')==FIXED
    assert validation['results']==sha(RUN/'predictions.npy')
    assert sha(RUN/'hold.evaluation.json')==read(RUN/'hold.features.json')['evaluation']
    p=np.load(RUN/'predictions.npy',allow_pickle=False)
    rows=read(RUN/'hold.evaluation.json')
    names=validation['methods']
    index=names.index('dynamic')
    assert p.shape==(len(rows),len(names)) and len(rows)==42186
    correct=(p==np.asarray([r['answer'] for r in rows])[:,None]).astype(np.int8)
    def section(pick,detail=False):
        keep=[i for i,r in enumerate(rows) if pick(r)]
        included=[rows[i] for i in keep]
        methods={}
        trial=correct[keep,index]
        for k,m in enumerate(names):
            arm=correct[keep,k]
            delta=trial-arm
            v=dict(correct=int(arm.sum()),accuracy=100*float(arm.mean()),
                   wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                   gain_points=100*float(delta.mean()))
            if detail and m in ('latest','content','frequency','shuffled','raw_best'):
                for group in ('repo','user'):
                    v[group]=ci(included,delta,group)
            methods[m]=v
        return dict(n=len(keep),workspaces=len({(r['user'],r['repo']) for r in included}),
                    methods=methods)
    conditions={
        'last_per_workspace':lambda r:r['terminal'],
        'rolling':lambda r:True,
        'switch':lambda r:r['switched'],
        'stay':lambda r:not r['switched'],
        'day':lambda r:r['gap']>=DAY,
        'week':lambda r:r['gap']>=7*DAY,
        'short':lambda r:r['n_terms']<=10,
        'short_no_exact':lambda r:r['n_terms']<=10 and r['no_exact'],
        'no_exact':lambda r:r['no_exact'],
        'api':lambda r:r['channel']=='api_call_received',
        'other_channels':lambda r:r['channel']!='api_call_received',
        'terminal_switch':lambda r:r['terminal'] and r['switched'],
        'terminal_short':lambda r:r['terminal'] and r['n_terms']<=10,
        'terminal_week':lambda r:r['terminal'] and r['gap']>=7*DAY}
    stats={}
    for name,selector in conditions.items():
        stats[name]=z=section(selector,name in ('last_per_workspace','rolling','switch','short','week'))
        a=z['methods']['dynamic']
        f=z['methods']['frequency']
        print(name,z['n'],a['correct'],f['correct'],round(f['gain_points'],3),f.get('repo',{}).get('interval_points',''),flush=True)
    all_fit=read(RUN/'boost.json')
    config=read(RUN/'fit.json')
    phases=dict(extract=read(RUN/'split.json')['seconds'],linear=config['seconds'],
          nonlinear=all_fit['seconds'],dev_features=read(RUN/'dev.features.json')['seconds'],
          hold_features=read(RUN/'hold.features.json')['seconds'],predict=read(RUN/'done.json')['seconds'])
    # Keep public parquet files and pseudonymized text histories local. Publish only hashes and aggregates.
    files=sorted(f for f in RUN.iterdir() if f.is_file())
    result=dict(status='complete, observational replay derived from the public AgentLogs metadata table',
        recorded=now(),protocol=plan,split=read(RUN/'split.json'),validation=validation,
        chart_key='last_per_workspace is primary. Switch and elapsed-time groups are conditional on the observed '
                  'task. They cannot be used as routing inputs. All differences are dynamic minus the named comparator.',
        results=stats,costs=dict(phase_seconds=phases,model_inference_calls=0,api_cny=0,gen_input_tokens=0,
          gen_output_tokens=0,embedding_tokens=0,scope='Local CPU feature extraction and fitting; CPU ranking '
          'on SCNet. No LLM used. Training features include chronological association counts. '
          'No agent execution, generation costs or compute rental included.'),
        source='https://huggingface.co/datasets/risenlab/agentlogs/tree/1.0-20261008/agent_sessions',
        citation='Richards et al., AgentLogs: A Dataset for Opening the Black Box of Cloud Agents on GitHub, '
                 'release 1.0-20261008, CC BY 4.0. Redacted and transformed into a closed-set forecast.',
        limitations=['Observed routing is a proxy for the intended task. Event channel and same repository '
                     'are available. Some API requests can be automated. A task ID is not a human assessment.',
                     'No current PR, branch, identity or results given to the estimator. Records without visible '
                     'prompts are outside the experiment. Restricting the objective to known tasks does not test '
                     'new task detection, recovering exact parameters or the success of actual execution.',
                     'Dev and holdout disjoint in actor and repository. Earlier user actions within a held-out '
                     'workspace become available after their time, not predictions or correctness. Outcomes used '
                     'only for scoring. Same-tick actions cannot see one another. Bounded lookback and 96-term cap.',
                     'The final eligible request can favor recent activity. Rolling outputs are correlated. '
                     'Bootstrap each repository or actor as a unit. Only one shuffle per prefix. '
                     'Secondary estimates are descriptive, not multiple-testing corrected.',
                     'First unpack command used an incorrect digest function name. Corrected and SHA-256 '
                     'checked the unchanged archive and replayed all decisions before scoring.'],
        code={p.relative_to(ROOT).as_posix():sha(p) for p in
             [Path(sr.__file__),*sorted(Path(__file__).resolve().parent.glob('*.py'))]},
        artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in files},report_seconds=perf_counter()-start)
    if DEST.exists():
        for k in ('recorded','report_seconds'):
            result[k]=read(DEST)[k]
    save(DEST,result)
    print(sha(DEST))


if __name__=='__main__':
    assert __debug__
    report()

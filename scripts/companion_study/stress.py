"""Post-hoc robustness, coverage, and auditable source examples from held-out projects."""
from pathlib import Path
from time import perf_counter
import numpy as np
import json
from associative_memory import companion_memory as app
from . import cold_score, peers, extension, cold
from .collect import RUN,ROOT,GROUPS,read,sha,save,now
from .score import paired
from scripts.return_study.paths import receipt,EXP

DEST=ROOT/'runs/companion-robustness-20261215'
DEST.mkdir(exist_ok=True)
CODE=frozenset(('py','c','h','cc','m','cpp','hpp','js','mjs','cjs','ts','tsx','jsx','go','rb','rs',
               'php','java','scala','kt','cs','swift','svelte','lua','vue','ipynb','ex','erl','clj','jl'))


def code(k):
    return k.rsplit('.',1)[-1].lower() in CODE


def measure(groups,hits,mask):
    result={}
    for k,v in hits.items():
        unit=groups[mask]
        result[k]=dict(hits=int(v[mask].sum()),mean=100*float(v[mask].mean()),
                       macro=100*float(np.mean([v[mask][unit==j].mean() for j in sorted(set(unit))])))
    return result


def cases():
    pred,_,names=cold_score.verify()
    rows=cold.load('unseen')
    options={k:pred[:,names.index(k)] for k in ('static','siblings','transfer')}
    group=np.array([r['repo'] for r in rows])
    seen=np.array([bool(r['eligible']) for r in rows])
    small=np.array([len(r['all_targets'])<=4 for r in rows])
    source=np.array([code(r['seed']) for r in rows])
    with_code=np.array([any(map(code,r['eligible'])) for r in rows])
    production=np.array([not cold.tr.cg.shape(r['seed'])[4] for r in rows])
    tests=np.array([any(cold.tr.cg.shape(k)[4] for k in r['eligible']) for r in rows])
    panels={}
    eligible_rows=[]
    for name,mask in dict(all=seen,small=seen&small,code_file=seen&source,
                           code_pair=source&with_code,small_code_pair=source&with_code&small,
                           production_pair=source&production&with_code,
                           tests=source&production&tests,other=seen&~source).items():
        hits={k:np.zeros(len(rows),int) for k in options}
        for i in np.flatnonzero(mask):
            r=rows[i]
            valid=set(r['eligible'])
            if 'pair' in name:
                valid={z for z in valid if code(z)}
            if name=='tests':
                valid={z for z in valid if cold.tr.cg.shape(z)[4]}
            for k,p in options.items():
                hits[k][i]=int(bool({r['order'][j] for j in p[i]}&valid))
            if name=='small_code_pair' and hits['static'][i]!=hits['transfer'][i]:
                eligible_rows.append((int(i),bool(hits['transfer'][i])))
        panels[name]=dict(n=int(mask.sum()),methods=measure(group,hits,mask),
                    transfer_gain_pp=paired(group[mask],100*(hits['transfer'][mask]-hits['static'][mask])))
        print(name,int(mask.sum()),*[round(panels[name]['methods'][k]['macro'],2) for k in options],
              np.round(panels[name]['transfer_gain_pp']['bounds'],2))
    selections=[]
    for flag in (True,False):
        index=next(i for i,f in eligible_rows if f==flag)
        r=rows[index]
        model=app.CompanionMemory()
        source_file=cold.path(r['repo'])
        prior={}
        with source_file.open(encoding='utf8') as f:
            for j,line in enumerate(f):
                commit,stamp,changes=json.loads(line)
                if j==r['step']:
                    assert commit==r['commit']
                    break
                prior[commit]=[p for k,p in changes if k!='D']
                model.observe(commit,day=stamp//86400,paths=prior[commit],deleted=[p for k,p in changes if k=='D'])
        live=model.suggest(r['seed'])
        output={k:[r['order'][j] for j in p[index]] for k,p in options.items()}
        assert [o.item for o in live.suggestions]==output['transfer']
        evidence=[]
        for choice in live.suggestions:
            for bridge,earlier in choice.nearby_uses:
                assert earlier in prior and bridge in prior[earlier] and choice.item in prior[earlier]
                evidence.append(dict(item=choice.item,other=bridge,commit=earlier))
        selections.append(dict(repo=r['repo'],commit=r['commit'],index=index,cue=r['seed'],
                     observed=r['eligible'],options=output,win=flag,witnesses=evidence,
                     url='https://github.com/'+r['repo']+'/commit/'+r['commit']))
    return panels,selections


def main():
    t=perf_counter()
    results,examples=cases()
    receipt(DEST/'report.json',dict(done=now(),seconds=perf_counter()-t,source=sha(cold.OUT/'results.json'),
        script=sha(Path(__file__)),results=results,examples=examples,code_suffixes=sorted(CODE),
        role='Post-hoc only. Each example is the first chronological disagreement of its sign on a code cue '
             'with at most four additional files and at least one already available code companion, in '
             'fixed project order. Score only code companions on pair panels and tests on tests panel. '
             'Witness pairs were present in a prior commit; this is not causal feature attribution.'))


if __name__=='__main__':
    main()

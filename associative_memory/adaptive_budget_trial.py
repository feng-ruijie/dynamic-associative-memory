"""Replay a query-dependent budget policy from retained retrieval score mass."""
import argparse
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .config import Config
from .model_cache import ROOT, SemanticEncoder
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


THRESHOLDS = (0.55,0.65,0.75,0.85,0.95)


def data_for(run, budget, seeded):
    test = read_json(budget/'scores.json')
    seeds = read_json(seeded/'scores.json')
    protocol = read_json(run/'protocol.json')
    benchmark_hash = digest(run/'protocol.json')
    if any(p['benchmark_sha256']!=benchmark_hash for p in (test['protocol'],seeds['protocol'])):
        raise ValueError('Budget outputs refer to a different benchmark')
    if seeds['protocol']['budget_result_sha256']!=digest(budget/'scores.json'):
        raise ValueError('Seeded results did not reuse the same budget contexts')
    ns = protocol['namespace']
    snapshot = run/'memory.sqlite'
    before = digest(snapshot)
    with Store(snapshot) as store:
        rid = ns+'__compact_paired'
        cfg = Config(**store.get_run(rid)['config'])
        if cfg.budget_tokens!=test['protocol']['baseline_budget']:
            raise ValueError('Baseline budget changed')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        engine = Retriever(store,encoder,cfg)
        notes = {n['memory_id']:set(n['source_ids']) for n in store.list_nodes(ns)}
        frozen = store.state_hash(ns,rid)
        cases = []
        for row in test['cases']:
            actual = engine.retrieve(rid,row['question'])
            if (actual['source_ids'],actual['context_tokens'])!=(row['original']['sources'],row['original']['evidence_tokens']):
                raise ValueError('The 2000-token baseline did not reproduce')
            short = set(row['lower']['sources'])
            included = set(actual['selected_ids'])
            weights = {n['memory_id']:max(0,n['score']) for n in actual['ranked'] if n['memory_id'] in included}
            denominator = sum(weights.values())
            retained = sum(weight*len(notes[mid]&short)/len(notes[mid]) for mid,weight in weights.items())
            coverage = retained/denominator if denominator else 0
            cases.append(dict(index=row['index'],question=row['question'],retained_relevance=coverage,
                              full=row['original'],short=row['lower']))
        if store.state_hash(ns,rid)!=frozen:
            raise ValueError('Evaluation changed the memory state')
    if digest(snapshot)!=before or any(not c['cached'] for c in cache.log):
        raise ValueError('Offline replay mutated a snapshot or made a model request')
    return ns,cases,seeds['cases']


def decision(row, rule):
    return 'full' if rule=='full' or (rule!='short' and row['retained_relevance']<rule) else 'short'


def evaluate(rows, seeded, rule):
    policies = {r['index']:decision(r,rule) for r in rows}
    answers = [r[policies[r['index']]] for r in rows]
    same = [r[policies[r['index']]] for r in seeded]
    return dict(n=len(rows),short_questions=sum(v=='short' for v in policies.values()),
                f1=100*mean(r['f1'] for r in answers),refusals=sum(r['refusal'] for r in answers),
                mean_prompt_tokens=mean(r['prompt_tokens'] for r in answers),
                seeded_generations=len(same),seeded_f1=100*mean(r['f1'] for r in same),
                seeded_refusals=sum(r['refusal'] for r in same))


def experiment(root, out):
    old = (root/'official_pilot_40',root/'answer_budget_conv26',root/'seeded_budget_conv26')
    new = (root/'official_replication_49',root/'answer_budget_conv49',root/'seeded_budget_conv49')
    plan = dict(code_sha256=digest(Path(__file__)),development='conv-26',test='conv-49',
                sources={b.name:digest(b/'scores.json') for a in (old,new) for b in a},
                thresholds=list(THRESHOLDS),computation='Use the fraction of full-context note score mass '
                  'retained by the shorter context. Select 1024 tokens if the fraction meets the threshold.',
                selection='Maximize development F1 among thresholds that use both budgets. Break ties with '
                          'lower total prompt tokens. Report all rules, including fixed budgets.',
                scope='Previously measured answers, reused for an offline policy replay. No new inference.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The adaptive budget replay protocol changed')
    if not protocol.exists():
        write_json(protocol,plan)
    rules = ('full','short',*THRESHOLDS)
    data = {}
    picked = None
    for paths in (old,new):
        name,rows,seeds = data_for(*paths)
        results = {str(t):evaluate(rows,seeds,t) for t in rules}
        if name==plan['development']:
            available = [t for t in THRESHOLDS if 0<results[str(t)]['short_questions']<len(rows)]
            picked = max(available,key=lambda t:(results[str(t)]['f1'],-results[str(t)]['mean_prompt_tokens'])) if available else 'full'
        if picked is None:
            raise ValueError('Choose the threshold on development before inspecting another dialogue')
        data[name]=dict(summary=results,cases=rows)
        print(name,{str(t):(round(results[str(t)]['f1'],2),round(results[str(t)]['mean_prompt_tokens']),
                            round(results[str(t)]['seeded_f1'],2)) for t in rules},flush=True)
    write_json(out/'scores.json',dict(protocol=plan,development_choice=picked,results=data))
    print('Selected threshold:',picked,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.output)

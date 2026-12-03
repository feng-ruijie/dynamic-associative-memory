"""Test whether question-only speaker cues improve a short evidence selection."""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
import re

from .budget import count_tokens
from .choice_evidence_erasure_trial import ask, request
from .choice_format_trial import RUNS, cases
from .choice_role_binding_trial import tallies
from .cli import read_json, write_json
from .config import Config
from .evidence import source_context
from .model_cache import ModelCache, ROOT, SemanticEncoder, canonical
from .public_history_packing_trial import pack
from .retrieval import Retriever
from .seeded_budget_trial import SEEDS
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


BUDGET = 1024
SPEAKER_BONUS = 0.12
ARMS = ('score_only','speaker_focus')
ORDER_SEED = 2026120135


def focus(run):
    entries,p = cases(run)
    ns = p['namespace']
    path = run/'memory.sqlite'
    fingerprint = digest(path)
    questions = []
    with Store(path) as store:
        rid = ns+'__compact_paired'
        full = Config(**store.get_run(rid)['config'])
        short = replace(full,budget_tokens=BUDGET)
        if full.budget_tokens!=2000:
            raise ValueError('Expected the existing full-budget response')
        cache = OfflineEmbeddingCache(full.embedding_digest)
        engine = Retriever(store,SemanticEncoder(cache),full)
        notes = {n['memory_id']:n for n in store.list_nodes(ns)}
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        speakers = sorted({r['speaker_id'] for r in raw.values() if r['speaker_id']})
        for case in entries:
            question = case['question']
            recalled = engine.retrieve(rid,question)
            if recalled['context']!=case['context']:
                raise ValueError('The recorded full context did not reproduce')
            mentioned = [name for name in speakers
                         if re.search(r'(?<!\w)'+re.escape(name)+r'(?!\w)',question,re.I)]
            focus = mentioned[0] if len(mentioned)==1 else None
            pool = set(recalled['selected_ids'])
            initial = {r['memory_id']:r['score'] for r in recalled['ranked'] if r['memory_id'] in pool}
            adjusted = {i:s+SPEAKER_BONUS*bool(focus and any(raw[src]['speaker_id']==focus
                          for src in notes[i]['source_ids'])) for i,s in initial.items()}
            representations = {}
            for arm,weights in zip(ARMS,(initial,adjusted)):
                ids = pack(weights,notes,raw,short)
                text,serialized = source_context([dict(source_ids=ids)],raw)
                tokens = count_tokens(text,short.tokenizer_sha256)
                if ids!=serialized or tokens>BUDGET or not set(ids)<=set(recalled['source_ids']):
                    raise ValueError('Focused context exceeded the budget or changed the original candidate set')
                representations[arm]=dict(text=text,sources=ids,tokens=tokens)
            questions.append(dict(case=case,focus=focus,representations=representations))
    if digest(path)!=fingerprint or any(not r['cached'] for r in cache.log):
        raise ValueError('Preparation changed a frozen file or made an inference request')
    return p,questions,fingerprint


def experiment(erasure, out, prepare_only):
    baseline = read_json(erasure)
    if baseline['protocol']['seeds']!=list(SEEDS) or len(baseline['cases'])!=32*len(SEEDS):
        raise ValueError('Expected the complete full-context seed comparison')
    historical = {(r['namespace'],r['index'],r['seed']):r for r in baseline['cases']}
    groups = [focus(run) for run in RUNS]
    plan = dict(code_sha256=digest(Path(__file__)),erasure_sha256=digest(erasure),seeds=list(SEEDS),
                order_seed=ORDER_SEED,budget=BUDGET,speaker_bonus=SPEAKER_BONUS,arms=['full',*ARMS],
                samples={p['namespace']:dict(snapshot_sha256=h,questions=[x['case']['index'] for x in rows],
                    context_sha256={str(x['case']['index']):{a:sha256(r['text'].encode()).hexdigest()
                                      for a,r in x['representations'].items()} for x in rows})
                         for p,rows,h in groups},
                hypothesis='Within the same short budget, promoting turns from a single named speaker '
                           'improves trap rejection versus ranking alone.',
                primary='Balanced accuracy with the archived full-context choices as an additional control.',
                scope='The selector sees the question and retrieved notes only. The offered answer is used '
                      'only by the constrained reader. The same chronological serialization and seeds apply to all arms.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=plan:
        raise ValueError('The speaker-focus protocol or prepared contexts changed')
    if not protocol.exists():
        write_json(protocol,plan)
    active = sum(x['focus'] is not None for _,rows,_ in groups for x in rows)
    altered = sum(x['representations'][ARMS[0]]['text']!=x['representations'][ARMS[1]]['text']
                  for _,rows,_ in groups for x in rows)
    print('Prepared questions with a unique speaker:',active,'contexts changed by the bonus:',altered,flush=True)
    if prepare_only:
        return
    cache = ModelCache(max_calls=32*len(SEEDS)*len(ARMS),context_length=16384)
    if any(cache.digests!=read_json(run/'inference.json')['digests'] for run in RUNS):
        raise ValueError('The local models changed')
    rng = Random(ORDER_SEED)
    observations = []
    for p,items,_ in groups:
        for item in items:
            case = item['case']
            for seed in SEEDS:
                archived = historical[case['namespace'],case['index'],seed]
                old_payload = request(case,case['context'],p,cache.client.model,seed)
                key = dict(backend='ollama_seeded_chat',request=old_payload,model_digest=cache.digests[cache.client.model])
                full = archived['arms']['stored_evidence']
                if (sha256(canonical(key).encode()).hexdigest()!=full['receipt']
                        or archived['originally_supported']!=case['supported']):
                    raise ValueError('The archived control is not the same question and decoder request')
                order = list(ARMS)
                rng.shuffle(order)
                answers = {'full':full}
                for arm in order:
                    answers[arm]=ask(cache,case,item['representations'][arm]['text'],p,seed)
                observations.append(dict(namespace=case['namespace'],index=case['index'],seed=seed,
                                         question=case['question'],supported=case['supported'],focus=item['focus'],
                                         retained_sources={k:r['sources'] for k,r in item['representations'].items()},
                                         answers=answers,**{a:r['accepts_candidate'] for a,r in answers.items()}))
            print(p['namespace'],f'q{case["index"]:04}',flush=True)
    partitions = {'all':observations,'unique_named_speaker':[r for r in observations if r['focus']]}
    partitions.update({p['namespace']:[r for r in observations if r['namespace']==p['namespace']] for p,_,_ in groups})
    stats = {name:{a:tallies(pop,a) for a in ('full',*ARMS)} for name,pop in partitions.items()}
    write_json(out/'scores.json',dict(protocol=plan,unique_speaker_questions=active,changed_context_questions=altered,
                                     summary=stats,cases=observations,calls=cache.log,cloud_calls=0))
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--erasure',type=Path,default=ROOT/'runs/choice_evidence_erasure/transitions.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    experiment(args.erasure,args.output,args.prepare_only)

"""Compare contiguous original excerpts with whole turns at the same budget."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from math import log1p
from pathlib import Path
import re
from statistics import mean

from .answer_budget_trial import LOWER_BUDGET
from .budget import _tokenizer, count_tokens
from .cli import read_json, write_json
from .config import Config
from .evidence import _terms, clean_source, source_context
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT, SemanticEncoder
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, verify_response
from .reader import SHORT_READER, is_refusal
from .retrieval import Retriever
from .store import Store
from .usage_data import digest
from .usage_gate_replay import OfflineEmbeddingCache


FULL_ANCHORS = 4
BODY_TOKENS = 48
STOPWORDS = frozenset('a an and are as at be been but by did do does for from had has have he '
                      'her his how in is it its of on or she that the their them they this to was '
                      'were what when where which who why will with would you your'.split())


def relevance_weights(question, records):
    targets = set(_terms(question))-STOPWORDS
    documents = Counter(t for record in records for t in set(_terms(clean_source(record))) & targets)
    return {t:log1p((len(records)-documents[t]+0.5)/(documents[t]+0.5)) for t in targets}


def best_excerpt(body, weights, tokenizer):
    """Return one verbatim interval when a source is longer than the body cap."""
    offsets = tokenizer.encode(body,add_special_tokens=False).offsets
    if len(offsets)<=BODY_TOKENS:
        return 0,len(body)
    breaks = [0,*[match.end() for match in re.finditer(r'(?<=[.!?])\s+|\n+',body)],len(body)]
    intervals = []
    for i,start in enumerate(breaks[:-1]):
        for end in breaks[i+1:i+3]:
            if start<end and len(tokenizer.encode(body[start:end],add_special_tokens=False).ids)<=BODY_TOKENS:
                intervals.append((start,end))
    if not intervals:
        step = BODY_TOKENS//2
        spans = [*range(0,len(offsets)-BODY_TOKENS+1,step),len(offsets)-BODY_TOKENS]
        for i in spans:
            start = offsets[i][0]
            for j in range(i+BODY_TOKENS-1,i-1,-1):
                end = offsets[j][1]
                if end>start and len(tokenizer.encode(body[start:end],add_special_tokens=False).ids)<=BODY_TOKENS:
                    intervals.append((start,end))
                    break
    if not intervals:
        raise ValueError('Could not extract a nonempty contiguous source interval')

    def priority(interval):
        start,end = interval
        return sum(weights.get(t,0) for t in sorted(set(_terms(body[start:end])))), end-start, -start

    return max(intervals,key=priority)


def pack_excerpts(ranked, notes, raw, question, cfg):
    tokenizer = _tokenizer(cfg.tokenizer_sha256)
    ordered = [notes[row['memory_id']] for row in ranked]
    sources = [raw[s] for note in ordered for s in note['source_ids']]
    weights = relevance_weights(question,sources)
    kept, selected_sources, snippets = [], {}, {}
    context, source_ids = '', []
    for position,note in enumerate(ordered):
        if len(kept)>=cfg.max_selected_nodes:
            break
        added = {}
        spans = {}
        for sid in note['source_ids']:
            if sid in selected_sources:
                continue
            row = raw[sid]
            body = clean_source(row)
            start,end = (0,len(body)) if position<FULL_ANCHORS else best_excerpt(body,weights,tokenizer)
            excerpt = body[start:end]
            if (start,end)!=(0,len(body)):
                added[sid] = dict(row,content=('[…] ' if start else '')+excerpt+(' […]' if end<len(body) else ''))
                spans[sid] = dict(start=start,end=end,text=excerpt)
            else:
                added[sid] = row
        proposed = kept+[note]
        available = {**selected_sources,**added}
        evidence, ids = source_context(proposed,available)
        if (len(evidence.encode('utf-8'))>cfg.budget_bytes
                or count_tokens(evidence,cfg.tokenizer_sha256)>cfg.budget_tokens):
            continue
        kept,selected_sources,context,source_ids = proposed,available,evidence,ids
        snippets.update(spans)
    if any(clean_source(raw[sid])[span['start']:span['end']]!=span['text'] for sid,span in snippets.items()):
        raise ValueError('An excerpt is not a verbatim original interval')
    return dict(context=context,source_ids=source_ids,excerpts=snippets,
                tokens=count_tokens(context,cfg.tokenizer_sha256))


def prepare(run, plan, prior):
    path = run/'memory.sqlite'
    checksum = digest(path)
    rows = []
    with Store(path) as source, Store(':memory:') as trial:
        source.conn.backup(trial.conn)
        ns = plan['namespace']
        engine_id = ns+'__compact_paired'
        original = Config(**trial.get_run(engine_id)['config'])
        cfg = replace(original,budget_tokens=LOWER_BUDGET)
        if original.budget_tokens!=plan['original_budget'] or original.evidence_layout!='compact':
            raise ValueError('The original compact profile changed')
        cache = OfflineEmbeddingCache(cfg.embedding_digest)
        encoder = SemanticEncoder(cache)
        short_id = ns+'__short_excerpt_control'
        trial.create_run(short_id,ns,'static',cfg.to_dict())
        engine = Retriever(trial,encoder,cfg)
        notes = {n['memory_id']:n for n in trial.list_nodes(ns)}
        raw = {r['interaction_id']:r for r in trial.list_raw(ns)}
        for case in prior:
            q = case['question']
            baseline = engine.retrieve(short_id,q)
            if baseline['source_ids']!=case['lower']['sources'] or baseline['context_tokens']!=case['lower']['evidence_tokens']:
                raise ValueError('The whole-turn 1024-token baseline did not reproduce')
            excerpts = pack_excerpts(baseline['ranked'],notes,raw,q,cfg)
            rows.append((case,baseline,excerpts))
    if digest(path)!=checksum or any(not call['cached'] for call in cache.log):
        raise ValueError('The frozen replay changed state or made an embedding request')
    return rows


def trial(run, baseline_run, output):
    baseline = read_json(baseline_run/'scores.json')
    official = read_json(run/'protocol.json')
    inherited = baseline['protocol']
    if (digest(run/'protocol.json')!=inherited['benchmark_sha256'] or digest(SOURCE)!=official['source_sha256']
            or inherited['lower_budget']!=LOWER_BUDGET):
        raise ValueError('The lower-budget baseline does not correspond to the given comparison')
    spec = dict(code_sha256=digest(Path(__file__)),baseline_sha256=digest(baseline_run/'scores.json'),
                benchmark_sha256=digest(run/'protocol.json'),namespace=inherited['namespace'],
                questions=inherited['questions'],budget=LOWER_BUDGET,original_budget=inherited['baseline_budget'],
                untrimmed_top=FULL_ANCHORS,excerpt_body_tokens=BODY_TOKENS,
                method='Use the original static candidate list. Preserve the first four ranked turns, then '
                       'select a contiguous source interval using query-term rarity. Keep the original timestamp and speaker.',
                primary='Paired author word-set F1 with identical generation settings.',
                reference_scope='Annotated turn presence counts source IDs. It does not determine whether a clipped span preserves the answer.')
    output.mkdir(parents=True,exist_ok=True)
    protocol = output/'protocol.json'
    if protocol.exists() and read_json(protocol)!=spec:
        raise ValueError('The excerpt experiment protocol changed')
    if not protocol.exists():
        write_json(protocol,spec)
    pending = prepare(run,spec,baseline['cases'])
    cache = ModelCache(max_calls=len(pending),context_length=inherited['window'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Local model version changed')
    rows = []
    for case,whole,excerpt in pending:
        old = case['lower']
        question = case['question']
        verification = dict(answer=old['answer'],answer_key=old['receipt'],context=whole['context'],
                            actual_citations=old['citation'])
        verify_response(verification,cache.digests[cache.client.model],inherited['temperature'],deployment_question=question)
        ids = excerpt['source_ids']
        schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
        messages = [dict(role='system',content=SHORT_READER),
                    dict(role='user',content=excerpt['context']+'\nQuestion: '+question)]
        response = cache.chat(messages,schema,'excerpt_evidence_reader',inherited['output_limit'],
                              temperature=inherited['temperature'])
        value = json.loads(response['message']['content'])
        if not set(value['source_ids'])<=set(ids):
            raise ValueError('Answer cited a source absent from its context')
        rows.append(dict(index=case['index'],question=question,whole=old,
                         excerpt=dict(answer=value['answer'],citation=value['source_ids'],sources=ids,
                                      evidence_tokens=excerpt['tokens'],prompt_tokens=response['prompt_eval_count'],
                                      receipt=cache.log[-1]['key'],clipped=excerpt['excerpts'])))

    qa = read_json(SOURCE)[official['sample_index']]['qa']
    qa_class,score = author_scorer()
    for row in rows:
        question = qa[row['index']]
        if question['question']!=row['question']:
            raise ValueError('Question differs from the frozen evaluation dataset')
        label = qa_class(question=question['question'],answer=question['answer'],category=question['category'],
                         evidence=question['evidence'],adversarial_answer=question.get('adversarial_answer'))
        gold = set(label.evidence or [])
        result = row['excerpt']
        result.update(f1=score(result['answer'],label,False)[1]['f1'],refusal=is_refusal(result['answer']),
                      recall=len(set(result['sources'])&gold)/len(gold) if row['whole']['recall'] is not None else None,
                      labeled_turns_clipped=sorted(gold&set(result['clipped'])))
        row['reference'] = label.reference()
    summary = {}
    for arm in ('whole','excerpt'):
        cases = [r[arm] for r in rows]
        summary[arm] = dict(f1=100*mean(r['f1'] for r in cases),refusals=sum(r['refusal'] for r in cases),
                            labeled_turn_presence=100*mean(r['recall'] for r in cases if r['recall'] is not None),
                            sources=mean(len(r['sources']) for r in cases),
                            mean_evidence_tokens=mean(r['evidence_tokens'] for r in cases))
    write_json(output/'scores.json',dict(protocol=spec,summary=summary,cases=rows,calls=cache.log,cloud_calls=0))
    print(spec['namespace'],summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--baseline',type=Path,default=ROOT/'runs/answer_budget_conv26')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    trial(args.run,args.baseline,args.output)

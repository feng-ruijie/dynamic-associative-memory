"""Audit evidence from a sentence index that requires no generative writes."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from associative_memory.blind_choice_trial import normalized
from associative_memory.cli import read_json, write_json
from associative_memory.fact_extraction import SENTENCE_BOUNDARY, normalize_attribute
from associative_memory.fact_retrieval import FactIndex
from associative_memory.official_pilot import SOURCE
from associative_memory.official_pilot_report import author_scorer
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_automatic_links_trial import get_reader
from scripts.live_locomo_fact_read import PROMPT, pack
from scripts.live_locomo_fact_write import DATA_SHA, DIALOGUES, turns_for
from scripts.live_memory_trial import file_hash
from scripts.live_version_holdout_trial import ANSWER_TOKENS, BATCH, TEMPLATE_SHA, TOKENIZER_SHA


CONDITIONS = (('atom',600),('atom',1400),('atom_full',600),('atom_full',1400))


def sentence_claims(turns):
    result = {}
    for row in turns:
        sentences = dict.fromkeys(s.strip() for s in SENTENCE_BOUNDARY.split(row['content']) if s.strip())
        if len(sentences)>1:
            fragments = []
            for text in sentences:
                if normalize_attribute(text):
                    attribute = row['topic']+'\n'+text
                    fragments.append(dict(key=normalize_attribute(attribute),attribute=attribute,quote=text,value=text))
            result[row['turn_id']] = fragments
    return result


def score_answers(reader, results, samples):
    requests = {}
    for row in results:
        message = row.pop('message')
        digest = sha256(message.encode()).hexdigest()
        row['request_sha256'] = digest
        requests[digest] = message
    answers = reader.generate_many(PROMPT,list(requests.values()),ANSWER_TOKENS,BATCH)
    by_hash = dict(zip(requests,answers,strict=True))
    qa,official = author_scorer()
    for row in results:
        original = samples[row['dialogue']]['qa'][row['index']]
        label = qa(question=row['question'],category=row['category'],answer=original.get('answer'),
                   adversarial_answer=original.get('adversarial_answer'),evidence=original['evidence'])
        reply = by_hash[row['request_sha256']]
        reference,score = official(reply,label,False)
        row.update(answer=reply,reference=reference,f1=score['f1'],
                   adversarial_correct=score.get('adversarial_correct',0))
    summary = []
    for cap in (600,1400):
        for subset in ('all','answerable',5):
            group = [x for x in results if x['cap']==cap and
                     (subset=='all' or subset=='answerable' and x['category']!=5 or subset==x['category'])]
            summary.append(dict(cap=cap,subset=subset,n=len(group),f1=100*mean(r['f1'] for r in group),
                                mean_input=mean(r['input_tokens'] for r in group),
                                correct_refusals=sum(r['adversarial_correct'] for r in group)))
    return summary,len(requests)


def audit(args):
    registered = read_json(args.read_protocol)
    if (file_hash(SOURCE)!=DATA_SHA or registered['data_sha256']!=DATA_SHA or registered['read_prompt']!=PROMPT
            or registered['encoder_code_sha256']!=file_hash(args.encoder)):
        raise ValueError('The sentence control must use the same frozen questions and encoder')
    for name,expected in [('tokenizer.json',TOKENIZER_SHA),('chat_template.jinja',TEMPLATE_SHA)]:
        if file_hash(args.model_dir/name)!=expected:
            raise ValueError('The tokenizer must match the answer experiment')
    conditions = (('atom',600),('atom',1400)) if args.heldout_answers else CONDITIONS
    plan = dict(code_sha256=file_hash(Path(__file__)),data_sha256=DATA_SHA,
                read_protocol_sha256=file_hash(args.read_protocol),encoder_sha256=EMBED_SHA,
                encoder_code_sha256=file_hash(args.encoder),conditions=[list(r) for r in conditions],
                tokenizer_sha256=TOKENIZER_SHA,chat_template_sha256=TEMPLATE_SHA,
                scope='Retrieval-only comparison on the answerable questions. Index original sentences '
                      'with semantically encoded query matching. Compare sentence excerpts and full source turns '
                      'without generating facts. Reference answers are used only after retrieval.')
    if args.heldout_answers:
        plan['scope'] = ('Answer all held-out questions with the same reader, using an index of original '
                         'sentences and no generative writes.')
        plan.update(reader_model=registered['model_revision'],reader_weights=registered['weights'],
                    reader_prompt=PROMPT,batch_size=BATCH,answer_tokens=ANSWER_TOKENS)
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'protocol.json',plan)
    reader = get_reader(args) if args.heldout_answers else None
    tokenizer = reader.tokenizer if reader else AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    encoder = get_encoder(args.encoder)
    samples = {s['sample_id']:s for s in read_json(SOURCE)}
    if args.heldout_answers:
        cases = [r for r in registered['cases'] if r['split']=='heldout']
    else:
        cases = [r for r in registered['cases'] if r['category']!=5]
    results = []
    for name in DIALOGUES:
        turns = turns_for(samples[name])
        index = FactIndex(turns,sentence_claims(turns),encoder)
        for q in cases:
            if q['dialogue']!=name:
                continue
            answer = normalized(str(samples[name]['qa'][q['index']].get('answer') or ''))
            short = q['category']==4 and 0<len(answer.split())<=8
            gold = set(q['evidence'])
            for row in pack(index,q['question'],len(turns),tokenizer,conditions):
                context = row['message'].rsplit('\nTurn boundary:',1)[0]
                if reader is None:
                    del row['message']
                results.append(dict(q,**row,short=short,
                                    literal=short and (' '+answer+' ') in (' '+normalized(context)+' '),
                                    evidence_recall=len(gold&set(row['sources']))/len(gold) if gold else 0))
        print('LOCOMO_SENTENCE_RETRIEVED',name,len(results),flush=True)
    if len(results)!=len(cases)*len(conditions):
        raise ValueError('Missing a frozen sentence control query')
    if reader is not None:
        summary,generated = score_answers(reader,results,samples)
        write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rows=results,generated=generated))
        print(summary,flush=True)
        return
    summary = []
    for label in ('previous','heldout'):
        for policy,cap in CONDITIONS:
            group = [r for r in results if (r['split'],r['policy'],r['cap'])==(label,policy,cap)]
            annotated = [r['evidence_recall'] for r in group if r['evidence']]
            summary.append(dict(split=label,policy=policy,cap=cap,n=len(group),
                                mean_input=mean(r['input_tokens'] for r in group),
                                evidence=100*mean(annotated),short_n=sum(r['short'] for r in group),
                                literal=sum(r['literal'] for r in group)))
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,rows=results))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--read-protocol',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--heldout-answers',action='store_true')
    audit(parser.parse_args())

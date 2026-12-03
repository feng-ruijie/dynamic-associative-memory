"""Test a reader that extracts a short source quote before writing its answer."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .evidence import clean_source
from .excerpt_budget_trial import prepare
from .local_smoke import object_schema, text
from .model_cache import ModelCache, ROOT
from .official_pilot import SOURCE
from .official_pilot_report import author_scorer, verify_response
from .reader import SHORT_READER, is_refusal
from .store import Store
from .usage_data import digest


QUOTE_RULE = (
    '\nBefore writing the answer, identify up to four brief verbatim quotes from the'
    ' turns supporting it. Put them in support, each with its original source_id.'
    ' Base the answer on those turns. If evidence is insufficient, use an empty'
    ' support array and answer Unknown.'
)


def quote_valid(raw, selected, support):
    if not isinstance(support,list) or not 1<=len(support)<=4:
        return False
    for item in support:
        if not isinstance(item,dict):
            return False
        sid,quote = item.get('source_id'),item.get('quote')
        if (not isinstance(sid,str) or sid not in selected or not isinstance(quote,str)
                or not 1<=len(quote.strip())<=180 or quote.strip() not in clean_source(raw[sid])):
            return False
    return True


def experiment(run, baseline_run, out):
    previous = read_json(baseline_run/'scores.json')
    inherited = previous['protocol']
    public = read_json(run/'protocol.json')
    if digest(run/'protocol.json')!=inherited['benchmark_sha256'] or digest(SOURCE)!=public['source_sha256']:
        raise ValueError('The short-context baseline has different provenance')
    ns = inherited['namespace']
    plan = dict(code_sha256=digest(Path(__file__)), baseline_sha256=digest(baseline_run/'scores.json'),
                benchmark_sha256=digest(run/'protocol.json'),namespace=ns,questions=inherited['questions'],
                original_budget=inherited['baseline_budget'],budget=inherited['lower_budget'],
                instruction=QUOTE_RULE.strip(),primary='Paired author word-set F1 with the same evidence.',
                secondary='Count literal source quotes and score a separate policy that abstains on missing or invalid quotes.')
    out.mkdir(parents=True,exist_ok=True)
    fixed = out/'protocol.json'
    if fixed.exists() and read_json(fixed)!=plan:
        raise ValueError('The quote-first protocol changed')
    if not fixed.exists():
        write_json(fixed,plan)
    pending = prepare(run,plan,previous['cases'])
    with Store(run/'memory.sqlite') as store:
        sources = {raw['interaction_id']:raw for raw in store.list_raw(ns)}
    cache = ModelCache(max_calls=len(pending),context_length=inherited['window'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Local model version changed')
    rows = []
    for earlier,retrieved,_ in pending:
        old = earlier['lower']
        question = earlier['question']
        verification = dict(answer=old['answer'],answer_key=old['receipt'],context=retrieved['context'],
                            actual_citations=old['citation'])
        _,baseline_output = verify_response(verification,cache.digests[cache.client.model],inherited['temperature'],
                                            deployment_question=question)
        ids = retrieved['source_ids']
        schema = object_schema({
            'support':{'type':'array','maxItems':4,'items':object_schema({
                'source_id':{'type':'string','enum':ids},
                'quote':{'type':'string','minLength':1,'maxLength':180},
            })},
            'answer':text(),
        })
        messages = [dict(role='system',content=SHORT_READER+QUOTE_RULE),
                    dict(role='user',content=retrieved['context']+'\nQuestion: '+question)]
        response = cache.chat(messages,schema,'quote_first_reader',inherited['output_limit'],
                              temperature=inherited['temperature'])
        value = json.loads(response['message']['content'])
        support = value['support']
        verified = quote_valid(sources,set(ids),support)
        reply = value['answer']
        gated = reply if verified or is_refusal(reply) else 'Unknown'
        rows.append(dict(index=earlier['index'],question=question,sources=ids,
                         plain=dict(answer=old['answer'],f1=old['f1'],refusal=old['refusal'],
                                    output_tokens=baseline_output,receipt=old['receipt']),
                         quote_first=dict(answer=reply,support=support,quote_valid=verified,
                                          output_tokens=response['eval_count'],receipt=cache.log[-1]['key']),
                         quote_required=dict(answer=gated)))
    sample = read_json(SOURCE)[public['sample_index']]
    qa_class,score = author_scorer()
    for row in rows:
        q = sample['qa'][row['index']]
        if q['question']!=row['question']:
            raise ValueError('Question differs from the verified baseline')
        label = qa_class(question=q['question'],answer=q['answer'],evidence=q['evidence'],category=q['category'])
        row['reference']=label.reference()
        for arm in ('quote_first','quote_required'):
            value = row[arm]['answer']
            row[arm].update(f1=score(value,label,False)[1]['f1'],refusal=is_refusal(value))
    summary = {arm:dict(f1=100*mean(r[arm]['f1'] for r in rows),refusals=sum(r[arm]['refusal'] for r in rows))
               for arm in ('plain','quote_first','quote_required')}
    summary['literal_quotes']=sum(r['quote_first']['quote_valid'] for r in rows)
    summary['average_output_tokens']={arm:mean(r[arm]['output_tokens'] for r in rows)
                                     for arm in ('plain','quote_first')}
    write_json(out/'scores.json',dict(protocol=plan,summary=summary,cases=rows,calls=cache.log,cloud_calls=0))
    print(ns,summary,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_pilot_40')
    parser.add_argument('--baseline',type=Path,default=ROOT/'runs/answer_budget_conv26')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.run,args.baseline,args.output)

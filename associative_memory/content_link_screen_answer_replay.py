"""Recover previously verified answers for exactly matching screened contexts."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .cli import read_json, write_json
from .evidence import source_context
from .model_cache import ROOT
from .official_pilot_report import verify_response
from .store import Store
from .usage_data import digest


def replay(run, screen, ablation, bounds_path, output):
    workflow = read_json(screen)
    ablated = read_json(ablation/'scores.json')
    protocol = read_json(run/'protocol.json')
    original = read_json(run/'scores.json')
    bounds = read_json(bounds_path)
    if (read_json(ablation/'protocol.json')['comparison']!=digest(run/'protocol.json')
            or workflow['chosen']!=bounds['rule'] or original['protocol']!=protocol):
        raise ValueError('The stored graph comparison and screening report disagree')
    model = read_json(run/'inference.json')
    known = {f"q{x['index']:04}":x for x in ablated['cases']}
    selected = [x for x in workflow['cases'] if x['namespace']==protocol['namespace']]
    with Store(run/'our_build.sqlite') as store:
        raw = {entry['interaction_id']:entry for entry in store.list_raw(protocol['namespace'])}
    rows = []
    for q in selected:
        prior = known[q['id']]
        target = q[workflow['chosen']]
        arm = 'static' if target['prompt_same'] else 'vector'
        previous = prior[arm]
        if q['question']!=prior['question'] or target['sources']!=previous['source_ids']:
            raise ValueError(f'An earlier answer does not cover the screened context for {q["id"]}')
        context,ids = source_context([dict(source_ids=previous['source_ids'])],raw)
        if ids!=previous['source_ids'] or sha256(context.encode('utf-8')).hexdigest()!=target['context_sha256']:
            raise ValueError('Reproduced context differs from the screened output')
        answer = previous['response']
        receipt = dict(answer=answer['answer'],actual_citations=answer['source_ids'],context=context,
                       answer_key=previous['receipt'])
        verify_response(receipt,model['digests'][model['model']],protocol['answer_temperature'],
                        deployment_question=q['question'])
        rows.append(dict(id=q['id'],reused_arm=arm,receipt=previous['receipt'],f1=previous['f1'],refusal=previous['refusal']))
    if len(rows)!=32 or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('The replay must cover all 32 answerable questions')
    if sorted(r['id'] for r in rows if r['reused_arm']=='vector')!=sorted(bounds['changed_questions']):
        raise ValueError('The set of changed contexts differs from the screening audit')
    score = 100*mean(r['f1'] for r in rows)
    control = original['summary']['ours']['answerable_f1']
    result = dict(namespace=protocol['namespace'],n=len(rows),rule=workflow['chosen'],original_f1=control,
                  screened_f1=score,difference_points=score-control,refusals=sum(r['refusal'] for r in rows),
                  full_receipts=sum(r['reused_arm']=='static' for r in rows),
                  no_graph_receipts=sum(r['reused_arm']=='vector' for r in rows),
                  construction=bounds['graph_construction_screened'],original_construction=bounds['graph_construction_full'],
                  source_hashes=[digest(p) for p in (screen,ablation/'scores.json',bounds_path,run/'scores.json')],
                  scope='Every screened context matched a previously verified answer request exactly. No new model calls.',
                  cases=rows)
    write_json(output,result)
    print({k:v for k,v in result.items() if k not in ('source_hashes','cases')},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--screen',type=Path,default=ROOT/'runs/content_link_screen/recall.json')
    parser.add_argument('--ablation',type=Path,default=ROOT/'runs/content_graph_replication_49')
    parser.add_argument('--bounds',type=Path,default=ROOT/'runs/content_link_screen/conv49_answer_bounds.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    replay(args.run,args.screen,args.ablation,args.bounds,args.output)

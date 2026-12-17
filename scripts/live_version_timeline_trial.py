"""Compare how the same retrieved version records are presented to the answer model."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory, render_turn, render_version_groups
from scripts.confirmed_history_trial import get_encoder
from scripts.live_memory_trial import DcuModel, file_hash
from scripts.live_version_priority_trial import (BATCH, BUDGET, EXCLUDED, LIMIT, PROMPT, questions, register)
from scripts.memconflict_pool_audit import contains, tokens
from scripts.natural_update_trial import word_metrics


SEED = 20261208571
PREVIOUS = {3, 4, 21, 22, 28, 29}
PROFILES = 5
ARMS = ('raw', 'linked', 'chronology', 'timeline')


def freeze(data, out):
    base, histories = register(data, out/'sample',seed=SEED,excluded=EXCLUDED|PREVIOUS,profiles=PROFILES)
    protocol = dict(base=base,code_sha256=file_hash(Path(__file__)),arms=list(ARMS),
                    scope='New MemConflict profiles with confirmed links simulated from published updates. '
                          'Raw retrieval remains a control. Linked, chronology and timeline use exactly the same '
                          'selected turns: existing grouping, chronological group ordering, and chronological '
                          'group ordering with an explicit immediately-previous marker. A separate reading-only '
                          'control supplies all three original witnesses along with retrieved distractors when '
                          'they fit the same byte and record budgets. All arms use one unchanged answer prompt.')
    path=out/'protocol.json'
    if path.is_file() and read_json(path)!=protocol:
        raise ValueError('Version timeline protocol differs')
    write_json(path,protocol)
    return protocol,histories


def layouts(records):
    linked = '\n'.join(render_turn(r) for r in records)
    ordered, chronological = render_version_groups(records, distinguish_previous=False)
    timeline, distinguished = render_version_groups(records)
    assert len(timeline.encode()) <= len(linked.encode()) <= BUDGET
    original = sorted(records,key=lambda r:r['seq'])
    raw = '\n'.join(render_turn(dict(r,revision_status=None)) for r in original)
    return dict(raw=dict(text=raw,sources=[r['turn_id'] for r in original]),
                linked=dict(text=linked,sources=[r['turn_id'] for r in records]),
                chronology=dict(text=ordered,sources=[r['turn_id'] for r in chronological]),
                timeline=dict(text=timeline,sources=[r['turn_id'] for r in distinguished]))


def controlled_group(truth, stored, found):
    head = truth[-1]
    records = [dict(stored[k],revision_status='current' if k==head else 'previous',effective_turn=head)
               for k in reversed(truth)]
    def size(rows):
        return len('\n'.join(render_turn(r) for r in rows).encode())

    if size(records)>BUDGET:
        return None
    for other in found:
        if other['turn_id'] not in truth and len(records)<LIMIT and size([*records, other])<=BUDGET:
            records.append(other)
    return records


def prepare(protocol, histories, out, encoder):
    rows = []
    skipped = 0
    for case in protocol['base']['cases']:
        first, middle, latest = case['witnesses']
        links={middle:first,latest:middle}
        order={}
        with LiveMemory(':memory:') as memory:
            for r in histories[case['persona']]:
                identity=r['id']
                order[identity]=memory.append('trial',identity,r['text'],replaces=links.get(identity))
                if identity==latest:
                    break
            stored={r['turn_id']:r for r in memory.turns('trial') if r['turn_id'] in case['witnesses']}
            for q in questions(case,order[first],order[middle]):
                options=dict(as_of=q.get('as_of'),limit=LIMIT,budget_bytes=BUDGET,encoder=encoder,follow_possible=False)
                linked=memory.recall('trial',q['text'],view='versions',**options)
                raw=memory.recall('trial',q['text'],view='history',**options)
                timeline=memory.recall('trial',q['text'],view='timeline',**options)
                variants=layouts(linked['records'])
                assert variants['linked']['text']==linked['context']
                assert variants['timeline']['text']==timeline['context']
                assert set(linked['source_ids'])==set(timeline['source_ids'])
                variants['raw']=dict(text=raw['context'],sources=raw['source_ids'])
                meta=dict(persona=case['persona'],field=case['field'],witnesses=case['witnesses'],
                          boundary=linked['as_of'],**q)
                rows.append(dict(**meta,cohort='retrieved',arms=variants))
                if q['kind'] in ('current','previous','unchanged'):
                    controlled=controlled_group(case['witnesses'],stored,linked['records'])
                    if controlled:
                        rows.append(dict(**meta,cohort='all_versions_visible',arms=layouts(controlled)))
                    else:
                        skipped+=1
        print('Prepared',case['persona'],case['field'],flush=True)
    write_json(out/'retrieval.json',dict(protocol=protocol,cases=rows,controlled_skipped_for_budget=skipped))


def summarize(rows):
    result={}
    for cohort in ('retrieved','all_versions_visible'):
        cases=[x for x in rows if x['cohort']==cohort]
        groups=dict(all=cases,**{kind:[r for r in cases if r['kind']==kind] for kind in sorted({r['kind'] for r in cases})})
        result[cohort]={kind:dict(n=len(items),**{arm:dict(correct=sum(r['arms'][arm]['correct'] for r in items),
                             wrong_version=sum(r['arms'][arm]['wrong_version'] for r in items),
                             f1=100*mean(r['arms'][arm]['f1'] for r in items)) for arm in ARMS})
                        for kind,items in groups.items() if items}
    return result


def score(protocol,out,model_dir):
    source=read_json(out/'retrieval.json')
    if source['protocol']!=protocol:
        raise ValueError('The retrieved inputs differ from the frozen protocol')
    rows=source['cases']
    model=DcuModel(model_dir,out/'receipts')
    prompts=[r['arms'][arm]['text']+f"\nTurn boundary: {r['boundary']}.\nQuestion: {r['text']}"
             for r in rows for arm in ARMS]
    outputs=iter(model.generate_many(PROMPT,prompts,40,BATCH))
    for row in rows:
        for arm in ARMS:
            reply=next(outputs)
            value=tokens(reply)
            expected=contains(value,row['expected'])
            wrong=any(contains(value,a) for a in row['alternatives'])
            view=row['arms'][arm]
            raw=view.pop('text')
            view.update(answer=reply,correct=expected and not wrong,wrong_version=wrong and not expected,
                        f1=word_metrics(reply,row['expected'])[0],context_sha256=sha256(raw.encode()).hexdigest())
    summary=summarize(rows)
    write_json(out/'results.json',dict(protocol=protocol,retrieval_sha256=file_hash(out/'retrieval.json'),
                                       cases=rows,summary=summary,generated=model.fresh,batches=model.fresh_batches))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('register','retrieve','answer'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--encoder',type=Path)
    parser.add_argument('--model-dir',type=Path)
    args=parser.parse_args()
    protocol,histories=freeze(args.data,args.output)
    if args.phase=='retrieve':
        prepare(protocol,histories,args.output,get_encoder(args.encoder))
    elif args.phase=='answer':
        score(protocol,args.output,args.model_dir)

"""Recover a failed analysis batch without losing any accepted or rejected outputs."""
from pathlib import Path
import sys
from locomo4 import LLM, Generate, check_json, load, now, read_json, run, stamp


def recover(gen, path):
    record=read_json(path)
    first=record['attempts'][0]['rows']
    schema=record['schema']
    results=[None]*len(first)
    for attempt in record['attempts']:
        for row in attempt['rows']:
            i=row['index']
            assert row['messages']==first[i]['messages']
            if not row.get('error') and row['finish']=='eos':
                results[i]=check_json(row['text'],schema)
    for i,result in enumerate(results):
        if result is not None:
            continue
        for j in range(3):
            # Sample afresh in the same transport as the initial analysis. Do not feed
            # a failed answer back, or make assumptions about the note's contents.
            seed=42+int(path.stem)*32+i+100000*j
            batch=gen.infer([first[i]['messages']],8192,record['attempts'][0]['temperature'],seed=seed)
            record['attempts'].append(batch)
            row=batch['rows'][0]
            row['index']=i
            try:
                if row['finish']!='eos':
                    raise ValueError('No EOS')
                results[i]=check_json(row['text'],schema)
            except (ValueError,TypeError) as exc:
                row['error']=str(exc)
                stamp(path.with_suffix('.recovery'),record)
            print(now(),path,i,j,row['output_tokens'],row.get('error','accepted'),flush=True)
            if results[i] is not None:
                break
    if not all(results):
        raise RuntimeError(f'Unresolved outputs at {path}')
    record['results']=results
    stamp(path.with_suffix('.json'),record)


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    model,tok,info=load(LLM)
    if info!=read_json(out/'protocol.json')['model']:
        raise ValueError('Unexpected model')
    gen=Generate(model,tok,out)
    for path in sorted((out/'amem/analyze').glob('*.retry')):
        if not path.with_suffix('.json').exists():
            recover(gen,path)
    run(out,model,tok,info)

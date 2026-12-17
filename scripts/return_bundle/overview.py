"""Account for all four BF16 workloads together without pooling task best scores."""
from pathlib import Path
from time import perf_counter
import re
import json
from .fit import ROOT, RUN, PREVIOUS, EXP, read, sha, now, save
from scripts.return_study.grade import read_answers

STAGES = {'two_task':(PREVIOUS/'operator','return-operator'),
          'three_task':(PREVIOUS/'binding','return-binding'),
          'bundle':(RUN/'operator','return-memory-bundle'),
          'path':(RUN/'path','return-three-hop')}
DEST = EXP/'return-costs-20261215.json'


def collect(folder):
    meta = read(folder/'setup.json')
    config = read(folder/'lock.json')
    env = read(folder/'environment-0.json')
    status = read(folder/'finished.json')
    rows,decode = read_answers(folder)
    assert status['n']==len(rows)==meta['calls']
    sizes = [v['input_tokens'] for v in rows.values()]
    output = [v['output_tokens'] for v in rows.values()]
    calls = (folder/'read.log').read_text(encoding='utf8')
    assert 'FINISHED' in calls
    groups = [json.loads(line) for line in (folder/'raw.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(row['input_tokens']<=g['width'] and row['output_tokens']<=config['max_new_tokens']
               for g in groups for row in g['rows'])
    padded = sum(g['width']*len(g['rows']) for g in groups)
    return dict(source=folder.relative_to(ROOT).as_posix(),setup=sha(folder/'setup.json'),validation=sha(folder/'results.json'),
        questions=meta['questions'],calls=len(rows),batches=len(groups),input_tokens=sum(sizes),padded_input=padded,
        output_tokens=sum(output),max_input=max(sizes),max_output=max(output),caps=status['caps'],
        aggregate_tokens_per_generation_second=sum(output)/decode,model_load_and_setup_seconds=env['load_seconds'],
        design_seconds=meta['seconds'],inference_seconds=status['seconds'],generation_seconds=decode,
        decode_definition='Wall time inside model.generate and device synchronization including prefill. '
           'Output includes first stop token. Throughput summed across a batch, not single-user decoding.',
        model=config['model'],dtype=env['dtype'],hardware=env['accelerator'],parameters=env['dtypes'],
        max_new_tokens=config['max_new_tokens'],context=config['context'],truncation=config['truncation'],
        oom_splits=calls.count('OOM without output'),paid_api_cny=status['api_cny'])


def verify_links(path):
    text = path.read_text(encoding='utf8')
    local = []
    for link in re.findall(r'\]\(([^)\s]+)\)',text):
        if '://' in link or link.startswith('#'):
            continue
        current = (path.parent/link.split('#')[0]).resolve()
        if not current.exists():
            raise ValueError(f'Missing report link: {link}')
        local.append(current.relative_to(ROOT).as_posix())
    return len(local)


def main():
    start = perf_counter()
    entries = {}
    controls = RUN/'controls-path'
    cut = read(controls/'summary.json')
    assert sha(controls/'events.json')==cut['output']
    assert sha(Path(__file__).with_name('cut.py'))==cut['script']
    assert sha(RUN/'path/setup.json')==cut['source']
    files = [Path(__file__),ROOT/'scripts/return_study/reader.py',ROOT/'scripts/return_study/grade.py',
             controls/'events.json',controls/'summary.json',Path(__file__).with_name('cut.py')]
    for label,(folder,name) in STAGES.items():
        record = EXP/(name+'-20261215.json')
        assert read(record)['status']=='complete'
        entries[label] = collect(folder)
        files.append(record)
        files.extend(folder/key for key in ('setup.json','lock.json','environment-0.json','raw.jsonl',
                                             'finished.json','read.log','read.exit','results.json'))
    totals = {k:sum(d[k] for d in entries.values()) for k in ('questions','calls','batches','input_tokens',
        'padded_input','output_tokens','caps','inference_seconds','generation_seconds','design_seconds',
        'paid_api_cny','oom_splits')}
    totals['model_tokens']=totals['input_tokens']+totals['output_tokens']
    totals['batched_throughput']=totals['output_tokens']/totals['generation_seconds']
    totals['max_output']=max(e['max_output'] for e in entries.values())
    totals['max_input']=max(e['max_input'] for e in entries.values())
    cached = read(DEST) if DEST.exists() else None
    data = dict(status='complete',recorded=cached['recorded'] if cached else now(),
         scope='Only four BF16 synthetic reader workloads. CPU fitting, extraction, replays and parity '
               'are reported in their respective receipts. Billing for remote hardware is unknown. '
               'Question counts refer to pre-arm cases. Paired cases and reused intent parses are dependent.',
         workloads=entries,total=totals,posthoc_path_cuts=cut,
         verification_seconds=cached['verification_seconds'] if cached else perf_counter()-start,
         artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in files})
    save(DEST,data)
    print(sha(DEST),totals)
    print('links',verify_links(EXP/'return-research-20261215.md'),verify_links(ROOT/'scripts/return_study/README.md'))


if __name__=='__main__':
    assert __debug__
    main()

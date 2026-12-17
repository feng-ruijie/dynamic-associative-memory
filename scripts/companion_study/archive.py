"""Publish source hashes, locked metrics and adverse results without combining populations."""
from pathlib import Path
import sys
from associative_memory import companion_memory as runtime
from scripts.return_study.grade import read_answers
from . import collect,extension,cohort,bridge,integration
from .collect import ROOT,EXP,sha,save,read,now,RUN,slug
from .audit import LOCK,verify
from .peer_score import LOCK as NEW_LOCK
from .cold_score import LOCK as COLD_LOCK,verify as check_cold

SRC = Path(__file__).parent


def source(folder,projects):
    records=[]
    for repo in projects:
        entry=read(folder/(slug(repo)+'.json'))
        assert entry['repo']==repo and entry['data']==sha(folder/(slug(repo)+'.jsonl'))
        records.append(entry)
    return dict(n=len(records),commits=sum(r['n'] for r in records),sources=records)


def write(label,root,extra,contents):
    f=EXP/(label+'-20261215.json')
    files = [p for p in root.rglob('*') if p.is_file()]+extra
    files.extend([Path(__file__),SRC/'collect.py',SRC/'prepare.py',SRC/'predict.py',SRC/'score.py',
                  ROOT/'scripts/return_study/paths.py',ROOT/'associative_memory/return_policy.py',
                  ROOT/'associative_memory/companion.py'])
    save(f,dict(status='complete',recorded=read(f)['recorded'] if f.exists() else now(),
                raw=root.relative_to(ROOT).as_posix(),**contents,
                artifacts={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}))
    print(f.name,sha(f),len(files))


def provenance(root):
    return {p.name:read(p) for p in root.glob('*.json') if p.name.endswith((
           '.design.json','.training.json','.fit.json','.meta.json','.extra.json')) or 'attempt' in p.name}


def check_reader(root):
    folder=root/'reader'
    answers,elapsed=read_answers(folder)
    report=read(folder/'report.json')
    assert len(answers)==report['cost']['n']
    assert sha(folder/'score.json')==report['output'] if 'output' in report else sha(folder/'scored.json')==report['verification']
    return dict(protocol=read(folder/'setup.json'),lock=read(folder/'lock.json'),reader=report)


def standard():
    verify()
    assert sha(RUN/'lock.json')==LOCK
    files=[SRC/(k+'.py') for k in ('audit','dev','freeze','reader','reader_score','train')]
    files.extend([ROOT/'scripts/session_return/boost.py',ROOT/'scripts/return_study/reader.py',
                  ROOT/'scripts/return_study/grade.py'])
    acquired={k:source(collect.SOURCE,v) for k,v in collect.GROUPS.items()}
    write('companion-history',RUN,files,dict(source=acquired,locked=read(RUN/'lock.json'),
        receipts=provenance(RUN),validation=read(RUN/'dev.json'),metrics=read(RUN/'results.json'),
        acquisition=read(RUN/'acquisition.json'),local_check=read(RUN/'audit.json'),**check_reader(RUN),
        limits=['Custom proxy using one seen file as a cue. Macro Hit@3 requires at least one known partner. '
                'Unedited files can be relevant. No author or issue content in features. All arms share one pool.',
                'The raw classifier and numeric reader have different candidate views. A smaller, already '
                'selected 15-candidate shortlist was sent as numbers and type flags. No file paths or code sent.',
                'A path outside the active window is unavailable even if it existed earlier. No claims of '
                'novelty for the general co-change task.']))


def novelty():
    p=extension.MORE
    assert sha(p/'novelty.lock.json')==NEW_LOCK and read(p/'results.json')['local_remote_exact']
    inputs=[SRC/(k+'.py') for k in ('extension','peers','peer_fit','peer_freeze','peer_score','peer_predict','train')]
    inputs.extend([ROOT/'associative_memory/peer_recall.py',ROOT/'scripts/session_return/boost.py'])
    inputs.extend(RUN/name for name in ('train.npz','train.labels.gz','validate.npz','validate.labels.gz',
                                         'cohort.trees.json','direct.trees.json','complete.trees.json'))
    write('companion-novelty',p,inputs,dict(source=source(extension.SOURCE,extension.EXTRA),
        lock=read(p/'novelty.lock.json'),selection=read(p/'selection.json'),receipts=provenance(p),
        result=read(p/'results.json'),local_check=read(p/'local.json'),
        anomalies=['Six repositories returned early EOF, then one still failed on the second pass. '
                   'The same projects were retried, with HTTP/1.1. All 28 were obtained, no replacements.',
                   'An early verification hit an in-progress SFTP file lock. Verified after transfer. No new inference.'],
        limits='New vs linked is known only for scoring. Forcing a novelty slot hurts repeated pairs. '
               'No score-based resampling or retuning on this cohort. Same ten original training repositories.'))


def cold():
    check_cold()
    p=cohort.OUT
    assert sha(p/'cold.lock.json')==COLD_LOCK and read(p/'results.json')['local_remote_exact']
    extra=[SRC/(k+'.py') for k in ('cold','cold_fit','cold_grade','cold_reader','cold_predict','cold_score',
               'bridge','integration','reader','reader_score','cohort','extension','peers','train','dev')]
    extra.extend(ROOT/'associative_memory'/(k+'.py') for k in ('companion_transfer','companion_memory','peer_recall'))
    extra.extend([ROOT/'scripts/return_study/reader.py',ROOT/'scripts/return_study/grade.py',
                   ROOT/'scripts/session_return/boost.py',runtime.CONFIG])
    extra.extend([p for d in [bridge.DEST,integration.PARITY] for p in d.glob('*.*')])
    assert sha(runtime.CONFIG)==runtime.DIGEST
    audits={k:read(integration.PARITY/(k+'.json')) for k in ('seen','new')}
    assert all(r['config']==runtime.DIGEST and r['runtime']==sha(Path(runtime.__file__)) for r in audits.values())
    check=read(bridge.DEST/'report.json')
    assert check['output']==sha(bridge.DEST/'selections.npy')
    write('companion-discovery',p,extra,dict(source=source(cohort.SOURCE,cohort.TEST),
        enrollment=read(p/'enrollment.json'),training=read(p/'train.json'),cold_lock=read(p/'cold.lock.json'),
        receipts=provenance(p),results=read(p/'results.json'),local_check=read(p/'local.json'),
        rank_intervention=check,intervention_spec=read(bridge.DEST/'lock.json'),deployment=audits,
        **check_reader(p),anomalies=['Initial precomputation called a token helper under the wrong module, '
        'and stopped before any feature files were written. Corrected the call before fitting or evaluation.',
        'The archive builder initially used the same field name for CPU and reader locks. '
        'They are stored separately as cold_lock and lock. Reindexed the builder digest for the earlier '
        'two new reports without changing any metrics or raw data.'],
        limits='New cohort has no repository overlap with either earlier evaluation. The earlier 28 repositories '
            'and ten original development projects now supply examples for fitting a new-anchor model. '
            'Added paths can include renames. Conditional ranking and roster coverage are separate estimands. '
            'Fixed-neighbor permutation and language readout are secondary analyses on the same projects.'))


if __name__=='__main__':
    assert __debug__
    for name in sys.argv[1:]:
        {'history':standard,'novelty':novelty,'discovery':cold}[name]()

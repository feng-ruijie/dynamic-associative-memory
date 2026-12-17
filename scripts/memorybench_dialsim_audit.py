"""Read-only structural audit of MemoryBench DialSim. No system is trained or evaluated."""
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from hashlib import sha1, sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/memorybench-study-20261214'
REPORT = ROOT/'benchmarks/reproduction/experiments/memorybench-dialsim-20261214.json'
GH = '0b34dc1b39ca23236f381df03de7fe20f77f8c15'
RELEASES = {
    'hf': ('THUIR/MemoryBench', '3acd60a4bd35b43b408f0e6db4c5f1e88df5e96d', 'metadata.json'),
    'full': ('THUIR/MemoryBench-Full', 'ff445ac92148b04d6ba15f16a267239838de1ee8', 'meta-full.json')}
SHOWS = ('DialSim-bigbang','DialSim-friends','DialSim-theoffice')
CHANNELS = ('embedder','bm25','a_mem','embedder_dialog','bm25_dialog')


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def git_blob(b):
    return sha1(('blob %d\0' % len(b)).encode()+b).hexdigest()


def split_question(prompt):
    # The instruction also contains "[Question]". Only the last occurrence starts the body.
    head, marker, tail = prompt.rpartition('[Question]')
    raw, end, remainder = tail.partition('[Answer]')
    assert head and marker and end and not remainder.strip() and raw.strip()
    body = raw.strip()
    norm = ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC',body).casefold()))
    return body, norm


def items(method, text):
    if method.endswith('_dialog'):
        sessions = re.findall(r'(?im)^\s*(?:Coversation|Conversation)\s*\[.*?Session #(\d+)\]',text)
        return [(int(n),) for n in sessions]
    return [(int(n),int(t)) for n,t in re.findall(r'(?m)^[^\n]+?Session #(\d+) Turn (\d+)\r?$',text)]


def pairs(rows):
    counts = Counter(p for ids in rows for p in combinations(sorted(set(ids)),2))
    return dict(unique=len(counts),repeated=sum(x>=2 for x in counts.values()),
                at_least_three=sum(x>=3 for x in counts.values()),maximum=max(counts.values(),default=0))


def load_split(folder,name,split):
    file = folder/'dataset'/name/split/'data-00000-of-00001.arrow'
    table = pa.ipc.open_stream(str(file)).read_all()
    columns = ['test_idx','dataset_name','input_prompt']
    if split=='train':
        columns.extend(k+m for m in CHANNELS for k in ('dialog_','implicit_feedback_'))
    rows = table.select(columns).to_pylist()
    for r in rows:
        assert r['dataset_name']==name
        r['body'], r['key'] = split_question(r['input_prompt'])
    assert len(rows)==len({q['test_idx'] for q in rows})
    return rows


def analyze(folder, name, sessions):
    train = load_split(folder,name,'train')
    test = load_split(folder,name,'test')
    testids = {r['test_idx'] for r in test}
    assert testids.isdisjoint({r['test_idx'] for r in train})
    testkeys = {r['key'] for r in test}
    trainkeys = {r['key'] for r in train}
    raw = {r['body'] for r in train}
    prompts = {r['input_prompt'] for r in train}
    overlap = [r['test_idx'] for r in test if r['body'] in raw]
    normalized_overlap = [r['test_idx'] for r in test if r['key'] in trainkeys]
    kept, dropped, duplicate, seen = [], [], [], set()
    for i,r in enumerate(train):
        if r['key'] in testkeys:
            dropped.append(r['test_idx'])
        elif r['key'] in seen:
            duplicate.append(r['test_idx'])
        else:
            kept.append(i)
            seen.add(r['key'])
    assert seen.isdisjoint(testkeys) and len(kept)==len(trainkeys-testkeys)
    manifest = dict(dataset=name, train_indices=[train[i]['test_idx'] for i in kept],
                    test_indices=[r['test_idx'] for r in test], excluded_same_body=dropped,
                    excluded_train_repeats=duplicate, test_repeated_across_split=normalized_overlap)
    # This is a prospective split. The only evaluation inputs exported are question text and ID.
    prompts_only = [{k:r[k] for k in ('dataset_name','test_idx','input_prompt')} for r in test]
    stats = dict(train=len(train),test=len(test),train_bodies=len(trainkeys),test_bodies=len(testkeys),
                 repeated_full_prompt=sum(r['input_prompt'] in prompts for r in test),
                 repeated_exact_body=len(overlap),repeated_normalized_body=len(normalized_overlap),
                 train_same_body=len(dropped),train_duplicate=len(duplicate),train_filtered=len(kept),
                 test_new_body_rows=len(test)-len(normalized_overlap),test_new_bodies=len(testkeys-trainkeys),
                 sessions=len(sessions),channels={})
    traces = []
    for method in CHANNELS:
        selections, positive, actions, sizes, turns = [], [], Counter(), [], Counter()
        for r in train:
            dialog = json.loads(r['dialog_'+method])
            fb = json.loads(r['implicit_feedback_'+method])
            assert dialog[0]['role']=='user' and fb[0]['round']==1
            retrieved = items(method,dialog[0]['content'])
            assert len(set(retrieved))==len(retrieved)==5
            assert all(e[0] in sessions for e in retrieved)
            sizes.append(len(dialog[0]['content']))
            turns[len(dialog)//2]+=1
            selections.append(retrieved)
            positive.append(fb[0]['satisfaction_score']==9)
            assert fb[0]['satisfaction_score'] in (3,9)
            actions.update(fb[0]['implicit_actions'] or ['none'])
        selected = [selections[i] for i in kept]
        stats['channels'][method] = dict(unit='session' if method.endswith('_dialog') else 'turn',
              all_training=pairs(selections), filtered=pairs(selected), positive_filtered=pairs(
                  [selections[i] for i in kept if positive[i]]), filtered_positive_n=sum(positive[i] for i in kept),
              first_round_actions=dict(actions), train_rounds={str(k):v for k,v in turns.items()},
              max_logged_first_input_characters=max(sizes))
        for i in kept:
            traces.append(dict(dataset=name,method=method,test_idx=train[i]['test_idx'],
                               first_context=[list(item) for item in selections[i]],
                               first_simulated_score=9 if positive[i] else 3))
    return stats, manifest, prompts_only, traces


def official_files(version):
    folder = OUT/version
    repo,revision,meta = RELEASES[version]
    index = read(OUT/meta)
    assert index['sha']==revision and index['id']==repo
    files = [OUT/meta, OUT/f'sizes-{version}.json']
    for row in index['siblings']:
        n = row['rfilename']
        if not n.startswith(('dataset/DialSim-','corpus/DialSim-')) or not n.endswith(('.txt','.jsonl','.arrow')):
            continue
        path = folder/n
        b = path.read_bytes()
        assert len(b)==row['size']
        if 'lfs' in row:
            assert sha256(b).hexdigest()==row['lfs']['sha256']
        else:
            assert git_blob(b)==row['blobId']
        files.append(path)
    assert len(files)==11
    return files


def save_once(p, obj):
    if p.exists():
        assert read(p)==obj, p
    else:
        with p.open('x',encoding='utf8') as f:
            json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')


def main():
    assert __debug__
    start = perf_counter()
    versions, manifest, files, outputs = {}, {}, [], []
    for v,(repo,revision,meta) in RELEASES.items():
        files.extend(official_files(v))
        index = read(OUT/f'sizes-{v}.json')
        assert not index['partial'] and not index['failed'] and not index['pending']
        catalog = {}
        for s in index['size']['splits']:
            if s['config'].startswith('Locomo-'):
                continue
            catalog.setdefault(s['config'],{})[s['split']]=s['num_rows']
        assert len(catalog)==18
        stats = {}
        manifest[v] = {}
        for name in SHOWS:
            text=json.loads((OUT/'hf/corpus'/(name+'.jsonl')).read_text(encoding='utf8'))['text']
            assert text.strip()==(OUT/'full/corpus'/(name+'.txt')).read_text(encoding='utf8').strip()
            sessions=set(map(int,re.findall(r'\[Date: [^\n]+ Session #(\d+)\]',text)))
            result, ids, test, traces = analyze(OUT/v,name,sessions)
            assert all(catalog[name][k]==result[k] for k in ('train','test'))
            stats[name]=result
            manifest[v][name]=ids
            for suffix,obj in [('filtered-training-traces',traces),('test-prompts-only',test)]:
                path=OUT/f'{v}-{name}-{suffix}.json'
                save_once(path,obj)
                outputs.append(path)
        totals={k:sum(r[k] for r in stats.values()) for k in next(iter(stats.values())) if k!='channels'}
        versions[v]=dict(repo=repo,revision=revision,non_locomo_catalog=catalog,
                         dialsim=stats,totals=totals)
        print(v,totals)
    ids_file=OUT/'dialsim-disjoint.json'
    save_once(ids_file, manifest)
    outputs.append(ids_file)
    gh_tree = read(OUT/'tree.json')
    assert gh_tree['sha']==GH
    git_hash = {e['path']:e['sha'] for e in gh_tree['tree']}
    files.append(OUT/'tree.json')
    for name in ('src/stepwise_off-policy.py','src/off-policy.py','src/on-policy.py',
                 'src/dataset/DialSim.py','src/dataset/utils.py','src/memory_systems.py',
                 'src/solver/base.py','src/dataset/LexEval.py','README.md','configs/datasets/domain.json'):
        filename = Path(name).name if name in ('src/stepwise_off-policy.py','src/off-policy.py') else name
        p=OUT/'github'/filename
        assert git_blob(p.read_bytes())==git_hash[name]
        files.append(p)
    report=dict(status='Complete descriptive audit only; no training, retrieval run or scoring',
        recorded=datetime.now().astimezone().isoformat(), source_commit=GH, versions=versions,
        python=sys.version, pyarrow=pa.__version__, script_sha256=digest(Path(__file__)),
        verification_note='Initial offline comparison compared tuples to JSON lists. Export explicit lists; '
                          'all 13 existing artifacts were re-checked without changes.',
        rule='Within each show, split the prompt at the last [Question] then [Answer]. '
             'Keep the original dates inside the question body. Exclude training rows matching any test body '
             'after NFKC, case folding and word tokenization. Keep the first remaining train row per normalized body '
             'in Arrow order. Do not edit test prompts or remove tests. Versions are alternatives, never pooled.',
        unit='For each training row use only the first user message of one published method. '
             'Count each unordered pair of its five different shown items once, within show, version and method. '
             'Repeated means at least two rows. Filtered counts require distinct question bodies. '
             'Positive means first simulated satisfaction=9 for that published action, not a label for individual edges.',
        limitations=['Official time contexts can differ for the same question text. No semantic deduplication. '
                     'No gold source pairs in the DialSim info schema. Exposure does not establish usefulness.',
                     'Some public test trace formats and structural repetition counts were inspected during research. '
                     'The manifest generator reads test IDs and prompts only. Never feed test dialogs, feedback or '
                     'answer metadata to training or prediction. Proposed filtered cohort is a custom ablation.',
                     'Other 15 tasks are catalog-level counts only. Full uses txt corpora, current loader expects jsonl.'],
        costs=dict(answers=0,retrieval_calls=0,new_model_input_tokens=0,new_model_output_tokens=0,
                   model_api_yuan=0,graph_builds=0,audit_seconds=perf_counter()-start),
        sources={p.relative_to(ROOT).as_posix():digest(p) for p in files},
        artifacts={p.relative_to(ROOT).as_posix():digest(p) for p in outputs})
    if REPORT.exists():
        pinned=read(REPORT)
        report['recorded']=pinned['recorded']
        report['costs']['audit_seconds']=pinned['costs']['audit_seconds']
    save_once(REPORT,report)
    print('Verified', len(files),'sources and',len(outputs),'derived files.',digest(REPORT))


if __name__=='__main__':
    main()

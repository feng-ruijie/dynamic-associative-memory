"""Frozen, paired test on published STALE conflict evidence and questions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
from urllib.request import urlopen

from associative_memory import cupmem_adapter
from associative_memory.cli import read_json, write_json
from scripts import cupmem_locomo_trial
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.cupmem_locomo_trial import BATCH_SIZE, format_states, run_writes
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash


DATASET = 'STALEproj/STALE'
DATASET_REVISION = '617c51dc200b5ab09970834144c7e51c77959af0'
SEED = 20261207143
ARMS = ('raw', 'original', 'grounded')
PROMPT = (
    'Answer the yes/no question at the point represented by the chronological dialogue. YES means the '
    'previous state still holds. NO means the evidence shows it no longer holds. UNKNOWN means '
    'there is not enough evidence to decide. Use the user statements. If state notes are supplied, '
    'use them only as a summary of the same statements. Output only YES, NO, or UNKNOWN.'
)


def fetch(url):
    with urlopen(url, timeout=40) as response:
        return json.load(response)


def register(out):
    rng = Random(SEED)
    offsets = sorted(rng.sample(range(1, 200), 6) + rng.sample(range(200, 400), 6))
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out/'protocol.json'
    plan = dict(dataset=DATASET, dataset_revision=DATASET_REVISION, seed=SEED, offsets=offsets,
                arms=list(ARMS), reader=PROMPT, batch_size=BATCH_SIZE, precision='BF16',
                model_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES), embedding_sha256=EMBED_SHA,
                adapter_sha256=file_hash(Path(cupmem_adapter.__file__)),
                write_trial_sha256=file_hash(Path(cupmem_locomo_trial.__file__)),
                code_sha256=file_hash(Path(__file__)),
                scope='Published evidence statements and official state-resolution questions. Six fixed offsets '
                      'from each half of the release, drawn before viewing these samples. The same question '
                      'must get YES with the old statement alone and NO with old plus new. Both CUPMem arms '
                      'add state notes to identical raw statements. No distractor sessions are used, so '
                      'this isolates update/use of evidence rather than retrieval in the full STALE benchmark.')
    if plan_path.is_file() and read_json(plan_path) != plan:
        raise ValueError('The holdout protocol differs from the frozen registration')
    if not plan_path.is_file():
        write_json(plan_path, plan)

    def revision():
        return fetch(f'https://huggingface.co/api/datasets/{DATASET}')['sha']

    def download(offset):
        url = (f'https://datasets-server.huggingface.co/rows?dataset={DATASET}&config=default'
               f'&split=train&offset={offset}&length=1')
        result = fetch(url)
        item = result['rows'][0]
        if item['row_idx'] != offset or result['num_rows_total'] != 400:
            raise ValueError('The published STALE sample layout changed')
        row = item['row']
        dates = [row['timestamps'][i] for i in sorted(row['relevant_session_index'])]
        return dict(offset=offset, uid=row['uid'], conflict=row['type'], old=row['M_old'], new=row['M_new'],
                    question=row['probing_queries']['dim1_query'], dates=dates)

    data_path = out/'samples.json'
    if not data_path.is_file():
        if revision() != DATASET_REVISION:
            raise ValueError('The dataset revision differs from the frozen protocol')
        with ThreadPoolExecutor(max_workers=4) as pool:
            samples = list(pool.map(download, offsets))
        if revision() != DATASET_REVISION:
            raise ValueError('The dataset changed while fetching the holdout')
        write_json(data_path, dict(offsets=offsets, samples=samples, dataset_revision=DATASET_REVISION))
    data = read_json(data_path)
    if (data['offsets'] != offsets or data['dataset_revision'] != DATASET_REVISION
            or [r['offset'] for r in data['samples']] != offsets):
        raise ValueError('Saved holdout differs from the frozen registration')
    print('Frozen public STALE sample offsets:', offsets, flush=True)
    return plan, data['samples'], file_hash(data_path)


def evidence(sample, checkpoint):
    text = f"Earlier ({sample['dates'][0]}): {sample['old']}"
    if checkpoint:
        text += f"\nLater ({sample['dates'][1]}): {sample['new']}"
    return text


def evaluate(args, protocol, samples, sample_sha):
    encoder = get_encoder(args.encoder)
    model = DcuModel(args.model_dir, args.output/'receipts')
    cases = [dict(grounded=arm == 'grounded', capture_checkpoints=True,
                  sessions=[(i, sample['dates'][i], [dict(role='user', content=sample[key])])
                            for i, key in enumerate(('old', 'new'))])
             for sample in samples for arm in ARMS[1:]]
    written = run_writes(args, cases, model, encoder)
    write_json(args.output/'profiles.json', dict(protocol=protocol, sample_sha256=sample_sha, profiles=written))
    prompts, records = [], []
    for i, sample in enumerate(samples):
        row = dict(offset=sample['offset'], uid=sample['uid'], conflict=sample['conflict'], arms={})
        for arm_index, arm in enumerate(ARMS):
            profile = written[2*i+arm_index-1] if arm_index else None
            target = dict(answers=[], error=profile.get('error') if profile else None)
            row['arms'][arm] = target
            for n in (0, 1):
                body = evidence(sample, n)
                if profile and profile.get('checkpoints'):
                    states = format_states(profile['checkpoints'][n], 'User')
                    if states:
                        body += '\nState notes:\n' + states
                prompts.append(body + '\nQuestion: ' + sample['question'])
        records.append(row)
    answers = iter(model.generate_many(PROMPT, prompts, 20, BATCH_SIZE))
    for row in records:
        for arm in ARMS:
            target = row['arms'][arm]
            target['answers'] = [next(answers), next(answers)]
            target['paired'] = [a.strip().rstrip('.').upper() for a in target['answers']] == ['YES', 'NO']
    groups = dict(all=records, **{kind: [r for r in records if r['conflict'] == kind]
                                for kind in sorted({r['conflict'] for r in records})})
    summary = {kind: dict(n=len(rows), **{arm: sum(r['arms'][arm]['paired'] for r in rows) for arm in ARMS})
               for kind, rows in groups.items()}
    write_json(args.output/'results.json', dict(protocol=protocol, sample_sha256=sample_sha, cases=records,
                                               summary=summary, generated=model.fresh, batches=model.fresh_batches))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkout', type=Path, default=Path('.local/baselines/cupmem-stale'))
    parser.add_argument('--dependencies', type=Path, default=Path('.local/baselines/cupmem-deps'))
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    args.grounded = False
    protocol, samples, sample_sha = register(args.output)
    if not args.prepare_only:
        if args.encoder is None or args.model_dir is None:
            parser.error('A model and an encoder are required for scoring')
        evaluate(args, protocol, samples, sample_sha)

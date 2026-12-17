"""Use real LoCoMo turns to measure before/after evidence availability."""
import argparse
from pathlib import Path
from statistics import mean

from associative_memory.blind_choice_trial import normalized
from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory
from associative_memory.official_pilot import SOURCE, digest
from associative_memory.official_pilot_report import author_scorer
from associative_memory.official_replication import raw_history
from scripts.live_memory_trial import ANSWER_PROMPT, DcuModel, MODEL_REVISION, SHARD_HASHES


DIALOGUES = ('conv-26', 'conv-42', 'conv-49')


def register(out):
    checksum = digest(SOURCE)
    source = read_json(SOURCE)
    groups = {}
    cases = []
    for namespace in DIALOGUES:
        protocol = read_json(Path('benchmarks/locomo') / (namespace + '.json'))
        sample = source[protocol['sample_index']]
        if protocol['source_sha256'] != checksum or sample['sample_id'] != namespace:
            raise ValueError('The published LoCoMo input changed')
        turns = raw_history(sample)['namespaces'][0]['raw_interactions']
        qa = sample['qa']
        groups[namespace] = turns, qa
        positions = {turn['interaction_id']: i for i, turn in enumerate(turns)}
        texts = [' ' + normalized(turn['content']) + ' ' for turn in turns]
        for index in protocol['questions']:
            q = qa[index]
            sources = q.get('evidence', [])
            reference = q.get('answer')
            answer = normalized(str(reference)) if reference is not None else ''
            if q['category'] != 4 or not answer or len(answer.split()) > 9 or not sources or not set(sources) <= positions.keys():
                continue
            first, last = min(positions[s] for s in sources), max(positions[s] for s in sources)
            needle = ' ' + answer + ' '
            if first < 10 or not any(needle in texts[positions[s]] for s in sources):
                continue
            if any(needle in text for text in texts[:first]):
                continue
            cases.append(dict(namespace=namespace, index=index, gold=sources, before=first, after=last + 1))
    plan = dict(source_sha256=checksum, code_sha256=digest(Path(__file__)), cases=cases,
                model='Qwen3.5-4B', revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES), precision='BF16',
                limit=6, budget_bytes=1800, scope='All eligible published single-hop questions. A short reference '
                'must occur verbatim in labeled evidence and be absent verbatim in earlier turns. Before runs '
                'before any marked source; after runs after all marked sources. Audit timing and visibility only; '
                'this does not label every before condition as definitely unanswerable.')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('The registered prefix comparison changed')
    if not path.exists():
        write_json(path, plan)
    print(len(cases), 'LoCoMo questions on', len(groups), 'dialogues with two checkpoints each', flush=True)
    return groups, plan


def evaluate(groups, plan, model):
    qa_class, score = author_scorer()
    rows = []
    for namespace, (turns, qa) in groups.items():
        cases = [r for r in plan['cases'] if r['namespace'] == namespace]
        callbacks = sorted((c[arm], c['index'], arm, c) for c in cases for arm in ('before', 'after'))
        visible = 0
        answers = {}
        with LiveMemory(':memory:') as memory:
            for cutoff, index, phase, case in callbacks:
                for turn in turns[visible:cutoff]:
                    memory.append(namespace, turn['interaction_id'], turn['content'], topic=turn['speaker_id'])
                visible = cutoff
                q = qa[index]
                received = memory.recall(namespace, q['question'], limit=plan['limit'], budget_bytes=plan['budget_bytes'])
                ids = received['source_ids']
                if received['as_of'] != cutoff or not set(ids) <= {x['interaction_id'] for x in turns[:cutoff]}:
                    raise ValueError('Prefix recall included a future interaction')
                if phase == 'before' and set(ids) & set(case['gold']):
                    raise ValueError('A before checkpoint included its future reference evidence')
                answer = model.generate(ANSWER_PROMPT, received['context'] + '\nQuestion: ' + q['question'], 40)
                label = qa_class(question=q['question'], answer=str(q['answer']), evidence=q['evidence'], category=q['category'])
                answers.setdefault(index, {})[phase] = dict(answer=answer, f1=score(answer, label, False)[1]['f1'],
                    evidence_recall=len(set(ids) & set(case['gold'])) / len(case['gold']), sources=ids, as_of=cutoff,
                    context_hash=received['context_hash'])
            for index, result in answers.items():
                for checkpoint in result.values():
                    replay = memory.recall(namespace, qa[index]['question'], as_of=checkpoint['as_of'],
                                           limit=plan['limit'], budget_bytes=plan['budget_bytes'])
                    if replay['context_hash'] != checkpoint['context_hash']:
                        raise ValueError('Later messages altered a saved prefix query')
                rows.append(dict(namespace=namespace, index=index, checkpoints=result))
        print(namespace, len(cases), 'prefix pairs verified', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    groups, plan = register(args.output)
    if args.prepare_only:
        return
    model = DcuModel(args.model_dir, args.output / 'receipts')
    rows = evaluate(groups, plan, model)
    summary = {phase: dict(n=len(rows), f1=100 * mean(r['checkpoints'][phase]['f1'] for r in rows),
                            recall=100 * mean(r['checkpoints'][phase]['evidence_recall'] for r in rows),
                            with_evidence=sum(r['checkpoints'][phase]['evidence_recall'] > 0 for r in rows))
               for phase in ('before', 'after')}
    write_json(args.output / 'scores.json', dict(protocol=plan, summary=summary, cases=rows, fresh_calls=model.fresh))
    print(summary, flush=True)


if __name__ == '__main__':
    main()

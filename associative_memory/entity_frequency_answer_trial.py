"""Score frequency-filtered entity links using the archived comparison reader."""
import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from . import entity_frequency_graph_trial as frequency
from . import entity_rule_answer_trial as reader
from .budget import count_tokens
from .cli import read_json
from .evidence import source_context
from .model_cache import ROOT
from .official_pilot import SOURCE
from .store import Store
from .usage_data import digest


def prepare(run, artifact):
    trial = read_json(artifact)
    before = read_json(ROOT/'runs/entity_rule_graph_trial/recall.json')
    if (trial['protocol']['code_sha256']!=digest(Path(frequency.__file__))
            or trial['protocol']['edge_trial_sha256']!=digest(ROOT/'runs/entity_rule_graph_trial/recall.json')):
        raise ValueError('The known frequency-filter comparison changed')
    public = read_json(run/'protocol.json')
    score = read_json(run/'scores.json')
    ns = public['namespace']
    snapshot = run/'our_build.sqlite'
    hash0 = digest(snapshot)
    if (score['protocol']!=public or score['verified_answers']!=120 or public['source_sha256']!=digest(SOURCE)
            or hash0!=before['protocol']['snapshot_sha256'][ns]):
        raise ValueError('The verified benchmark or snapshot changed')
    original = {r['qid']:r for r in score['cases'] if r['category']!=5}
    group = trial['dialogues'][ns]
    if len(group['cases'])!=32 or {r['id'] for r in group['cases']}!=set(original):
        raise ValueError('The frequency-filter answer comparison requires the frozen set of 32 questions')
    registration = dict(code_sha256=digest(Path(__file__)),answer_harness_sha256=digest(Path(reader.__file__)),
                        retrieval_trial_sha256=digest(artifact),original_score_sha256=digest(run/'scores.json'),
                        namespace=ns,rule='frequency_filtered',questions=[r['id'] for r in group['cases']],
                        primary='Paired F1 under the previously fixed 10-percent key-frequency rule.')
    tokenizer = public['our_configuration']['tokenizer_sha256']
    rows = []
    with Store(snapshot) as store:
        raw = {r['interaction_id']:r for r in store.list_raw(ns)}
        for row in group['cases']:
            qid = row['id']
            previous = read_json(run/(qid+'.json'))['ours']
            target = row['arms']['frequency_filtered']
            context,citations = source_context([dict(source_ids=target['sources'])],raw)
            if (sha256(context.encode()).hexdigest()!=target['context_hash'] or count_tokens(context,tokenizer)!=target['tokens']
                    or citations!=target['sources'] or row['question']!=original[qid]['question']
                    or sha256(previous['context'].encode()).hexdigest()!=row['arms']['generated']['context_hash']):
                raise ValueError('Archived retrieval context differs from the scheduled answer request')
            rows.append((int(qid[1:]),row['question'],previous,context,citations,original[qid]))
    if digest(snapshot)!=hash0:
        raise ValueError('The frozen graph changed')
    return public,registration,rows,group['summary']


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_49')
    parser.add_argument('--graph',type=Path,default=ROOT/'runs/entity_frequency_graph_trial/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    with patch.object(reader,'prepare',prepare):
        reader.experiment(args.run,args.graph,args.output)

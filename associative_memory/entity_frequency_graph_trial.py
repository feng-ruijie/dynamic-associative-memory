"""Remove frequent entity keys from edge eligibility while keeping note vectors fixed."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import entity_rule_graph_trial as base
from .adjacent_evidence_trial import inputs
from .cli import read_json, write_json
from .embedding import representation
from .model_cache import ROOT
from .usage_data import digest


FREQUENCY_FRACTION = 0.10


def graph_variants(notes, encoder):
    original = base_rule_edges(notes,encoder)['entity_similarity']
    normalized = {n['memory_id']:{k.casefold().strip() for k in n['entity_keys'] if k.strip()} for n in notes}
    counts = Counter(k for keys in normalized.values() for k in keys)
    allowed = {k for k,f in counts.items() if f/len(notes)<FREQUENCY_FRACTION}
    indexed = {n['memory_id']:representation(n) for n in notes}
    filtered = [dict(n,entity_keys=sorted(normalized[n['memory_id']]&allowed)) for n in notes]
    with patch.object(base,'representation',lambda n:indexed[n['memory_id']]):
        rare = base_rule_edges(filtered,encoder)['entity_similarity']
    return {'unfiltered':original,'frequency_filtered':rare}


base_rule_edges = base.rule_edges


def experiment(root, old, out):
    report = read_json(old)
    if report['protocol']['code_sha256']!=digest(Path(base.__file__)):
        raise ValueError('The original edge trial implementation changed')
    prereg = dict(code_sha256=digest(Path(__file__)),edge_trial_sha256=digest(old),
                  fraction=FREQUENCY_FRACTION,model_requests=0,
                  hypothesis='Dropping shared keys that occur in at least 10 percent of notes reduces '
                             'rule-generated edges while preserving annotated evidence.',
                  primary='Paired evidence recall, complete evidence and edge count at the same budget.',
                  scope='Reuses the same notes and embedding inputs. The rule changes only which keys permit '
                        'a candidate link. The dialogues have already been examined.')
    out.mkdir(parents=True,exist_ok=True)
    protocol = out/'protocol.json'
    if protocol.exists() and read_json(protocol)!=prereg:
        raise ValueError('The frequency-filter protocol changed')
    if not protocol.exists():
        write_json(protocol,prereg)
    prior = read_json(root/'evidence_budget_trial/summary.json')
    arms = ('vector','generated','unfiltered','frequency_filtered')
    outputs = {}
    with patch.object(base,'rule_edges',graph_variants), patch.object(base,'ARMS',arms):
        for n in ('49','42'):
            group = list(inputs(prior,root/f'note_metadata_replication_{n}/recall.json',
                                root/f'official_replication_{n}'))[-1]
            ns,snapshot,checksum,cases = group
            if report['protocol']['snapshot_sha256'][ns]!=checksum:
                raise ValueError('Frozen input differs from the original rule graph')
            result,rows = base.compare(ns,snapshot,checksum,cases)
            baseline = {r['id']:r['arms']['entity_similarity'] for r in report['dialogues'][ns]['cases']}
            if any(r['arms']['unfiltered']['context_hash']!=baseline[r['id']]['context_hash'] for r in rows):
                raise ValueError('The unfiltered control did not reproduce the original context')
            outputs[ns]=dict(summary=result,cases=rows)
            print(ns,result,flush=True)
    write_json(out/'recall.json',dict(protocol=prereg,dialogues=outputs,model_requests=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--old',type=Path,default=ROOT/'runs/entity_rule_graph_trial/recall.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    experiment(args.runs,args.old,args.output)

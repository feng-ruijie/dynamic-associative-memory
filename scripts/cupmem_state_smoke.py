"""Exercise the upstream CUPMem state store with fixed decisions and no model calls."""
import argparse
import json
from pathlib import Path

from associative_memory.cupmem_adapter import REVISION, UPSTREAM, upstream


def run(checkout, dependencies=None):
    upstream(checkout, dependencies)
    from cup_mem.memory.models import SessionDelta, UpdateDecision
    from cup_mem.store_layer import ProfileStore

    store = ProfileStore()
    city = ('location_and_living', 'current_base_location')
    commute = ('routine_and_transport', 'current_commute_mode')

    def apply(session, track, value, operation, target=''):
        date = f'2026-01-{session:02d}'
        change = SessionDelta(delta_id=f'd-{session}-{track[1]}', session_id=f's_{session:03d}',
                              session_index=session, session_time=date, bucket=track[0], local_track=track[1],
                              proposed_value=value, source_type='explicit', evidence_chunk_ids=[f'utterance-{session}'],
                              confidence=1.0)
        return store.apply_update(change, UpdateDecision(operation, 'fixed smoke-test decision', target), timestamp=date)

    apply(1, city, 'Porto', 'ADD')
    apply(1, commute, 'train', 'ADD')
    before = store.to_snapshot()
    previous = store.get_active_for_track(*city)[0]
    changed = apply(2, city, 'Lisbon', 'REPLACE', previous.item_id)
    assert changed['applied_action'] == 'REPLACE'
    assert [item.value for item in store.get_active_for_track(*city)] == ['Lisbon']
    assert [item.value for item in store.get_stale_for_track(*city)] == ['Porto']
    assert [item.value for item in store.get_active_for_track(*commute)] == ['train']
    return dict(upstream=UPSTREAM, revision=REVISION, scope='Original storage code with fixed update decisions. '
                'No model calls or natural-language update detection.', before=before, after=store.to_snapshot())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--dependencies', type=Path, help='Optional isolated dependencies directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.checkout, args.dependencies)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('CUPMem: Lisbon active, Porto archived, train unchanged.')

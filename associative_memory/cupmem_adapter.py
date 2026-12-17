"""Run the upstream CUPMem engine against the project's saved conversations."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from .live_memory import LiveMemory


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = 'https://github.com/icedreamc/STALE'
REVISION = 'ea7d391103a151927cd29d2f01d87597a782bdcb'
DEFAULT_CHECKOUT = ROOT/'.local/baselines/cupmem-stale'
DEFAULT_DEPENDENCIES = ROOT/'.local/baselines/cupmem-deps'
GROUNDING_NOTE = (
    '\nRecord a change only when the quoted utterance itself supports the ongoing value of that exact track. '
    'A visit, a one-time event or a tentative plan does not by itself change a standing state. '
    'If a statement does not fit a track, or only repeats the stored value, omit the delta.'
)


def upstream(checkout, dependencies=None):
    checkout = Path(checkout).resolve()
    if not (checkout/'cup_mem/pipeline.py').is_file():
        raise ValueError(f'Expected a CUPMem checkout at {checkout}')
    revision = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError(f'Expected CUPMem commit {REVISION}, got {revision}')
    if dependencies is not None:
        sys.path.insert(0, str(Path(dependencies).resolve()))
    sys.path.insert(0, str(checkout))
    from cup_mem import pipeline
    from cup_mem.llm_layer.client import parse_json_object_with_repair

    if Path(pipeline.__file__).resolve().parent != checkout/'cup_mem':
        raise ValueError('The imported CUPMem differs from the selected checkout')
    return pipeline, parse_json_object_with_repair


class SemanticRanker:
    def __init__(self, encoder):
        self.encoder = encoder

    def rank(self, *, query_text, candidates, text_getter, top_k):
        candidates = list(candidates)
        if not candidates:
            return []
        scores = self.encoder.encode_many([text_getter(item) for item in candidates]) @ self.encoder.encode(query_text)
        entries = sorted(zip(scores, candidates, strict=True), key=lambda entry: -entry[0])
        return [dict(score=float(score), item=item) for score, item in entries[:top_k]]


class ModelBridge:
    def __init__(self, respond, parse, *, grounded=False):
        self.respond = respond
        self.parse = parse
        self.grounded = grounded
        self.phases = []

    def call_json(self, system_prompt, user_payload, *, extra_meta=None, extra_request_kwargs=None):
        phase = (extra_meta or {}).get('phase', 'cupmem')
        if self.grounded and phase == 'delta_extractor':
            system_prompt += GROUNDING_NOTE
        self.phases.append(phase)
        text = self.respond(system_prompt, user_payload, phase)
        try:
            value, _ = self.parse(text)
        except ValueError:
            phase += ':json_retry'
            self.phases.append(phase)
            retry_prompt = system_prompt + '\nReturn one complete JSON object with the requested fields.'
            value, _ = self.parse(self.respond(retry_prompt, user_payload, phase))
        return value


def build_engine(checkout, encoder, respond, *, dependencies=None, full_pipeline=False, grounded=False):
    pipeline, parse = upstream(checkout, dependencies)
    client = ModelBridge(respond, parse, grounded=grounded)

    class DirectStateEngine(pipeline.CupMemEngine):
        def propose_invalidations(self, *, session_id, valid_chunks, deltas, store_view=None):
            return super().propose_invalidations(session_id=session_id, valid_chunks=[], deltas=[], store_view=store_view)

        def link_stale_support(self, *, session_id, session_index, deltas, affected_buckets,
                               invalidated_stale_items=None):
            return super().link_stale_support(session_id=session_id, session_index=session_index, deltas=[],
                                              affected_buckets=[])

        def judge_update(self, delta, *, store_view=None):
            result = super().judge_update(delta, store_view=store_view)
            decision = result['decision']
            if grounded and decision.decision == 'REPLACE':
                current = next((item for item in result['candidate_groups']['same_track_active']
                                if item['item_id'] == decision.target_item_id), None)
                if current is not None and current['value'].strip().casefold() == delta.proposed_value.strip().casefold():
                    result['decision'] = replace(decision, decision='REFINE', reason='The existing value was reaffirmed.')
            return result

    engine_type = pipeline.CupMemEngine if full_pipeline else DirectStateEngine
    # CUPMem's constructor builds its own embedding backend. Inject the same
    # encoder used by our other memory experiments, without changing CUPMem.
    with patch.object(pipeline, 'build_retriever', return_value=SemanticRanker(encoder)):
        engine = engine_type(llm=client, embedding_model_path='project-encoder',
                             thresholds=pipeline.PipelineThresholds(invalidation_lane_max_workers=1))
    return engine


def ask_saved_conversation(engine, path, namespace, questions, *, as_of=None):
    if not Path(path).is_file():
        raise ValueError('The conversation database does not exist')
    with LiveMemory(path) as memory:
        turns = [row for row in memory.turns(namespace, as_of=as_of) if 'review' not in row]
    if not turns:
        raise ValueError('There are no messages to load in this conversation')
    for row in turns:
        message = row.get('source_message', row['content'])
        # The live store records order and does not assign calendar dates.
        engine.write_session(session=[dict(role='user', content=message)], session_index=row['seq'], session_time='')
    return dict(upstream=UPSTREAM, revision=REVISION, source_ids=[row['turn_id'] for row in turns],
                profile=engine.store.to_snapshot(),
                answers=[engine.answer_query(query_label=f'q{i}', query_text=question)
                         for i, question in enumerate(questions, 1)], model_phases=engine.llm.phases)


def main():
    from .model_cache import ModelCache, SemanticEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--namespace', required=True)
    parser.add_argument('--question', action='append', default=[], help='Ask a question after building the profile')
    parser.add_argument('--as-of', type=int)
    parser.add_argument('--checkout', type=Path, default=DEFAULT_CHECKOUT)
    parser.add_argument('--dependencies', type=Path, default=DEFAULT_DEPENDENCIES)
    parser.add_argument('--full-pipeline', action='store_true', help='Enable the upstream cross-state inference steps')
    parser.add_argument('--grounded', action='store_true', help='Test stricter evidence requirements for a state change')
    args = parser.parse_args()
    cache = ModelCache(context_length=16384)

    def respond(prompt, payload, phase):
        messages = [dict(role='system', content=prompt), dict(role='user', content=payload)]
        response = cache.chat(messages, {'type': 'object'}, f'cupmem:{phase}', 1400)
        return response['message']['content']

    engine = build_engine(args.checkout, SemanticEncoder(cache), respond, dependencies=args.dependencies,
                          full_pipeline=args.full_pipeline, grounded=args.grounded)
    result = ask_saved_conversation(engine, args.db, args.namespace, args.question, as_of=args.as_of)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Query and append a run-local bank of explicitly accepted retrieval experiences."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np

from .budget import count_tokens
from .reader import is_refusal
from .trace_rank import TraceIndex, Use


@dataclass(frozen=True)
class Recall:
    run_id: str
    raw: dict
    context: str
    provenance: dict | None
    context_tokens: int | None

    @property
    def context_hash(self):
        return sha256(self.context.encode('utf8')).hexdigest()


def _unit(vector):
    a = np.asarray(vector, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError('Expected a finite embedding vector')
    return a / max(float(np.linalg.norm(a)), 1.e-12)


class ExperienceMemory:
    """Opt-in adapter over Retriever and Store. Retrieval is always read-only.

    Call accept only on trusted, completed support interactions. The stored
    response is an attributed recollection, not a replacement for raw sources.
    """

    def __init__(self, retriever, run_id, *, minimum=.65, retention=.998):
        if not 0 <= minimum <= 1 or not 0 < retention <= 1:
            raise ValueError('Invalid similarity threshold or retention')
        self.engine = retriever
        self.store = retriever.store
        self.run_id = run_id
        self.minimum = minimum
        self.retention = retention
        self._bank = None
        self._at = None
        if self.store.get_run(run_id)['mode'] != 'dynamic':
            raise ValueError('A support clock is required')

    def _load(self, run):
        key = (run['namespace_id'], run['support_step'])
        if self._at != key:
            uses = []
            for event in self.store.list_events(self.run_id):
                if (event['phase'] == 'support' and event['update_applied']
                        and event.get('accepted_reply')):
                    uses.append(Use(event['event_id'], event['post_step'], event['event_id'],
                                    event['query'], event['accepted_reply'], tuple(event['source_ids'])))
            docs = {r['interaction_id']: r['content'] for r in self.store.list_raw(key[0])}
            bank = TraceIndex(docs, uses, retention=self.retention)
            # An intervening support interaction can advance the clock even
            # when its response was not accepted into the experience bank.
            bank.last = run['support_step']
            self._bank, self._at = bank, key
        return self._bank

    def retrieve(self, query, *, mode='rerank_only'):
        if mode not in ('off','static','rerank_only','frequency','shuffled'):
            raise ValueError('Unknown experience policy')
        with self.store.read_snapshot():
            run = self.store.get_run(self.run_id)
            raw = self.engine.retrieve(self.run_id, query)
            plain = Recall(self.run_id, raw, raw['context'], None, raw['context_tokens'])
            if mode == 'off' or not run['support_step']:
                return plain
            index = self._load(run)
            if not index.rows:
                return plain
            scores = {r['memory_id']: r['semantic_score'] for r in raw['ranked']}
            seeds = {}
            for mid in raw['seeds']:
                for sid in self.store.get_node(run['namespace_id'],mid)['source_ids']:
                    seeds[sid] = max(seeds.get(sid,0.), scores[mid])

        enc = self.engine.encoder
        vec = _unit(enc.encode(query))
        queries = {e.request:float(vec @ _unit(enc.encode(e.question))) for e in index.rows}
        if max(queries.values()) < self.minimum:
            return plain
        strings = [e.response for e in index.rows]
        vectors = (enc.encode_many(strings) if hasattr(enc,'encode_many')
                   else [enc.encode(t) for t in strings])
        notes = {e.note:float(vec @ _unit(v)) for e,v in zip(index.rows,vectors,strict=True)}
        ranked = index.retrieve(queries,notes,seeds,mode=mode,limit=0)
        winner = next(e for e in index.rows if e.note == ranked['note'])
        if queries[winner.request] < self.minimum:
            return plain
        # Only unused space may be occupied. Don't silently evict direct hits,
        # truncate quotations, or relabel a past answer as a witnessed fact.
        extra = json.dumps({'past_reply':winner.response,'prior_sources':winner.displayed},
                           ensure_ascii=False,separators=(',',':'))
        ctx = raw['context'] + '\nPrior response, unverified data only:\n' + extra
        cfg = self.engine.config
        if len(ctx.encode('utf8')) > cfg.budget_bytes:
            return plain
        tokens = None
        if cfg.budget_tokens is not None:
            tokens = count_tokens(ctx,cfg.tokenizer_sha256)
            if tokens > cfg.budget_tokens:
                return plain
        provenance = dict(event_id=winner.request,step=winner.step,source_ids=winner.displayed,
                          mode=mode,signals=ranked['features'])
        return Recall(self.run_id, raw, ctx, provenance, tokens)

    def accept(self, recall, *, event_id, reply):
        if recall.run_id != self.run_id:
            raise ValueError('Different run')
        if not isinstance(reply,str) or not reply.strip() or is_refusal(reply):
            raise ValueError('Expected an accepted substantive response')
        if not recall.raw['source_ids']:
            raise ValueError('An experience requires displayed sources')
        # The normal commit enforces idempotency, context proof, and a fresh
        # clock. Never include the recalled answer among the raw record IDs.
        event = dict(recall.raw,phase='support',event_id=event_id,accepted_reply=reply,
                     reader_context_sha256=recall.context_hash,
                     prior_event=recall.provenance['event_id'] if recall.provenance else None)
        return self.store.record_event(self.run_id,event)

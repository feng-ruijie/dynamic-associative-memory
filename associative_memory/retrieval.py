"""Read-only vector and one-hop retrieval with an explicit UTF-8 byte budget.

No answering or learning happens in this module.  A caller may subsequently
submit the returned selection as a simulated support event to Store.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Any

import numpy as np

from .config import Config
from .contextual_usage import ContextualUsage, Selection, combine, promote
from .semantic_replay import SemanticReplay, rescore
from .embedding import representation
from .budget import count_tokens
from .evidence import hybrid_scores, include_adjacent, source_context


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _source_block(record: dict) -> str:
    return "\n".join(
        [
            f"[source {record['interaction_id']}]",
            f"speaker: {_text(record.get('speaker_id'))}",
            f"role: {_text(record.get('speaker_role'))}",
            f"recorded_at: {_text(record.get('recorded_at'))}",
            record["content"],
        ]
    )


def build_context(
    selected_records: list[dict],
    source_by_id: dict[str, dict],
    raw_mode: bool = False,
    layout: str = 'legacy',
) -> tuple[str, list[str]]:
    """Serialize whole records, including each source exactly once.

    Source IDs are returned in first-appearance order.  This same pure function
    is used by storage to validate feedback, so IDs cannot be fabricated by
    inserting marker-like text into a source message.
    """
    if layout == 'compact' and not raw_mode:
        return source_context(selected_records, source_by_id)
    blocks: list[str] = []
    source_ids: list[str] = []
    seen_sources: set[str] = set()
    for record in selected_records:
        if raw_mode:
            ids = [record["interaction_id"]]
        else:
            lines = [
                f"[memory {record['memory_id']}]",
                record["content"],
                f"context: {_text(record.get('context'))}",
                f"index_status: {record.get('index_status', 'active')}",
            ]
            if record.get("event_time_text"):
                lines.append(f"event_time: {record['event_time_text']}")
            blocks.append("\n".join(lines))
            ids = sorted(set(record["source_ids"]))
        for source_id in ids:
            if source_id not in seen_sources:
                source = source_by_id[source_id]
                blocks.append(_source_block(source))
                seen_sources.add(source_id)
                source_ids.append(source_id)
    return "\n\n".join(blocks), source_ids


class Retriever:
    """Retrieve from a run's frozen notes; never mutate the graph or clock."""

    def __init__(self, store, encoder, config: Config):
        self.store = store
        self.encoder = encoder
        self.config = config
        self._history = None

    def _contextual_history(self, run_id, step):
        # Store support rows are append-only. Reload after any committed change.
        key = (run_id, step)
        if self._history is None or self._history[0] != key:
            events = (Selection(identity, text, nodes)
                      for identity, text, nodes, _ in self.store.support_selections(run_id))
            index = SemanticReplay if self.config.usage_ranking == 'semantic' else ContextualUsage
            self._history = key, index(events, retention=self.config.retention)
        return self._history[1]

    def _similarities(self, query: str, records: dict[str, dict], raw_mode: bool):
        ids = sorted(records)
        if not ids:
            return {}
        texts = [
            records[item_id]["content"] if raw_mode else representation(records[item_id])
            for item_id in ids
        ]
        query_vector = np.asarray(self.encoder.encode(query), dtype=float)
        if hasattr(self.encoder, "encode_many"):
            matrix = np.asarray(self.encoder.encode_many(texts), dtype=float)
        else:
            matrix = np.asarray([self.encoder.encode(text) for text in texts], dtype=float)
        if query_vector.ndim != 1 or matrix.ndim != 2:
            raise ValueError("encoder must return one-dimensional document vectors")
        if matrix.shape != (len(ids), query_vector.size):
            raise ValueError("query and document embedding dimensions do not match")
        if not np.isfinite(query_vector).all() or not np.isfinite(matrix).all():
            raise ValueError("encoder returned non-finite values")
        qnorm = float(np.linalg.norm(query_vector))
        norms = np.linalg.norm(matrix, axis=1)
        if not np.isfinite(qnorm) or not np.isfinite(norms).all():
            raise ValueError("embedding norms overflowed")
        if qnorm == 0:
            scores = np.zeros(len(ids))
        else:
            denom = norms * qnorm
            scores = np.divide(
                matrix @ query_vector,
                denom,
                out=np.zeros(len(ids)),
                where=denom != 0,
            )
        return {item_id: float(np.clip(score, -1.0, 1.0)) for item_id, score in zip(ids, scores)}

    def retrieve(self, run_id: str, query: str) -> dict:
        # Keep the run clock, nodes and both edge layers in one SQLite view.
        # Otherwise a concurrent support commit could mix weights from one
        # step with pre_step from another and undermine stale-event checks.
        with self.store.read_snapshot():
            return self._retrieve(run_id, query)

    def _retrieve(self, run_id: str, query: str) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        run = self.store.get_run(run_id)
        if Config(**run["config"]) != self.config:
            raise ValueError("retrieval configuration differs from the run configuration")
        if self.config.encoder_id == 'qwen3-embedding:0.6b' and getattr(self.encoder,'model_id',None) != self.config.encoder_id:
            raise ValueError('Run requires the pinned semantic encoder')
        mode = run["mode"]
        if mode not in {"raw", "vector", "static", "dynamic"}:
            raise ValueError(f"unsupported mode: {mode}")
        namespace = run["namespace_id"]
        raw_records = self.store.list_raw(namespace)
        source_by_id = {row["interaction_id"]: row for row in raw_records}
        raw_mode = mode == "raw"
        if raw_mode:
            records = dict(source_by_id)
        else:
            records = {
                row["memory_id"]: row
                for row in self.store.list_nodes(namespace)
                if row.get("index_status", "active") in {"active", "uncertain"}
            }
        cosine = self._similarities(query, records, raw_mode)
        compact = not raw_mode and self.config.evidence_layout == 'compact'
        if compact:
            cosine = hybrid_scores(query, records, source_by_id, self.encoder, cosine)
        relevance = {item_id: max(0.0, score) for item_id, score in cosine.items()}
        direct = sorted(records, key=lambda item_id: (-cosine[item_id], item_id))[: self.config.direct_k]
        seeds = [item_id for item_id in direct if relevance[item_id] > 0][: self.config.seed_k]
        candidates = set(direct)
        paths: dict[str, list[dict]] = {}

        if mode in {"static", "dynamic"}:
            # Merge multiple qualified relation types before counting neighbors.
            semantic: dict[str, dict[str, dict]] = {}
            for edge in self.store.list_semantic_edges(namespace):
                lo, hi = edge["node_lo"], edge["node_hi"]
                if lo not in records or hi not in records or lo == hi:
                    continue
                score = float(edge["semantic_score"])
                if edge.get("status", "active") != "active" or score < self.config.semantic_threshold:
                    continue
                for first, second in ((lo, hi), (hi, lo)):
                    previous = semantic.setdefault(first, {}).get(second)
                    if previous is None:
                        semantic[first][second] = {"score": score, "relation_types": [edge["relation_type"]]}
                    else:
                        previous["score"] = max(previous["score"], score)
                        previous["relation_types"] = sorted(set(previous["relation_types"] + [edge["relation_type"]]))
            for seed in seeds:
                neighbors = sorted(
                    semantic.get(seed, {}).items(), key=lambda pair: (-pair[1]["score"], pair[0])
                )[: self.config.semantic_degree_cap]
                for neighbor, edge in neighbors:
                    candidates.add(neighbor)
                    paths.setdefault(neighbor, []).append(
                        {
                            "kind": "semantic",
                            "seed_id": seed,
                            "edge_score": edge["score"],
                            "relation_types": edge["relation_types"],
                            "seed_score": relevance[seed],
                            "contribution": relevance[seed] * edge["score"],
                        }
                    )

        contextual = mode == "dynamic" and self.config.usage_ranking == 'contextual'
        semantic_replay = mode == "dynamic" and self.config.usage_ranking == 'semantic'
        recall = {}
        if semantic_replay and run["support_step"] and self.config.beta_usage and self.config.usage_degree_cap:
            history = self._contextual_history(run_id, run["support_step"])
            recall = history.activate(history.similarities(query, self.encoder), relevance, set(seeds),
                                      limit=self.config.history_query_k or self.config.seed_k,
                                      degree=self.config.usage_degree_cap,
                                      allow_unseeded=bool(self.config.history_query_k))
            for target, vote in recall.items():
                paths.setdefault(target, []).append(vote)
                candidates.add(target)
        elif contextual and run["support_step"] and self.config.beta_usage:
            history = self._contextual_history(run_id, run["support_step"])
            extra = history.paths(query, {s: relevance[s] for s in seeds}, records,
                                  self.config.usage_degree_cap, learning_rate=self.config.learning_rate,
                                  max_weight=self.config.max_weight)
            for target, votes in extra.items():
                candidates.add(target)
                paths.setdefault(target, []).extend(votes)
        elif mode == "dynamic" and not contextual and not semantic_replay:
            usage: dict[str, dict[str, float]] = {}
            for edge in self.store.list_usage_edges(run_id, effective=True):
                lo, hi = edge["node_lo"], edge["node_hi"]
                if lo not in records or hi not in records or lo == hi:
                    continue
                weight = float(edge["weight"])
                if weight <= 0:
                    continue
                for first, second in ((lo, hi), (hi, lo)):
                    usage.setdefault(first, {})[second] = weight
            for seed in seeds:
                neighbors = sorted(
                    usage.get(seed, {}).items(), key=lambda pair: (-pair[1], pair[0])
                )[: self.config.usage_degree_cap]
                for neighbor, weight in neighbors:
                    candidates.add(neighbor)
                    normalized = min(1.0, weight / self.config.max_weight)
                    paths.setdefault(neighbor, []).append(
                        {
                            "kind": "usage",
                            "seed_id": seed,
                            "edge_score": normalized,
                            "effective_weight": weight,
                            "seed_score": relevance[seed],
                            "contribution": relevance[seed] * normalized,
                        }
                    )

        if (mode == "dynamic" and not semantic_replay and run["support_step"] and self.config.history_query_k
                and self.config.beta_usage and self.config.usage_degree_cap):
            history = self._contextual_history(run_id, run["support_step"])
            extra = history.recall_pairs(query, set(seeds), relevance, self.config.usage_degree_cap,
                                         self.config.history_query_k, learning_rate=self.config.learning_rate,
                                         max_weight=self.config.max_weight)
            for target, votes in extra.items():
                candidates.add(target)
                paths.setdefault(target, []).extend(votes)

        ranked: list[dict] = []
        for item_id in sorted(candidates):
            item_paths = paths.get(item_id, [])
            semantic_score = max((p["contribution"] for p in item_paths if p["kind"] == "semantic"), default=0.0)
            usage_score = (combine(item_paths) if contextual else
                           max((p["contribution"] for p in item_paths if p["kind"] == "usage"), default=0.0))
            bonus = 0. if semantic_replay else self.config.beta_usage * usage_score
            score = relevance[item_id] + self.config.beta_semantic * semantic_score + bonus
            if compact:
                # Give content links a bounded boost; broad links alone should not
                # displace strong direct hits. Keep learned usage weights separate.
                score = relevance[item_id] + self.config.beta_semantic * semantic_score * relevance[item_id] + bonus
            ranked.append(
                {
                    "memory_id": item_id,
                    "score": score,
                    "semantic_score": relevance[item_id],
                    "association_score": semantic_score,
                    "usage_score": usage_score,
                    "direct": item_id in direct,
                    "paths": item_paths,
                }
            )
        ranked.sort(key=lambda item: (-item["score"], item["memory_id"]))
        if compact:
            ranked = include_adjacent(ranked, records, source_by_id, seeds)
            candidates.update(row['memory_id'] for row in ranked)
        if semantic_replay and recall:
            base = {r['memory_id']:r['score'] for r in ranked}
            extra = rescore(base, recall, k=self.config.max_selected_nodes,
                            slots=self.config.promotion_slots or self.config.max_selected_nodes,
                            gain=self.config.beta_usage)
            for row in ranked:
                if row['memory_id'] in extra:
                    row['promotion_bonus'] = extra[row['memory_id']]
                    row['score'] += row['promotion_bonus']
            ranked.sort(key=lambda r:(-r['score'],r['memory_id']))
        elif mode == "dynamic" and self.config.promotion_slots:
            support = {r['memory_id']:r['usage_score'] for r in ranked if r['usage_score']>0}
            baseline = {r['memory_id']:r['score']-self.config.beta_usage*r['usage_score'] for r in ranked}
            extra = promote(baseline, support, k=self.config.max_selected_nodes,
                            slots=self.config.promotion_slots, beta=self.config.beta_usage,
                            learning_rate=self.config.learning_rate/self.config.max_weight)
            for row in ranked:
                mid = row['memory_id']
                if mid in extra:
                    row['promotion_bonus'] = extra[mid]
                    row['score'] += extra[mid]
            if extra:
                ranked.sort(key=lambda r:(-r['score'],r['memory_id']))

        selected_records: list[dict] = []
        selected_ids: list[str] = []
        skipped: list[dict] = []
        context = ""
        source_ids: list[str] = []
        for item in ranked:
            item_id = item["memory_id"]
            if len(selected_ids) >= self.config.max_selected_nodes:
                skipped.append({"memory_id": item_id, "reason": "selection_cap"})
                continue
            proposed_records = selected_records + [records[item_id]]
            proposed_context, proposed_sources = build_context(proposed_records, source_by_id, raw_mode, self.config.evidence_layout)
            size = len(proposed_context.encode("utf-8"))
            if size > self.config.budget_bytes:
                skipped.append({"memory_id": item_id, "reason": "byte_budget", "would_use_bytes": size})
                continue
            if self.config.budget_tokens is not None:
                tokens = count_tokens(proposed_context, self.config.tokenizer_sha256)
                if tokens > self.config.budget_tokens:
                    skipped.append({'memory_id': item_id, 'reason': 'token_budget', 'would_use_tokens': tokens})
                    continue
            selected_records = proposed_records
            selected_ids.append(item_id)
            context, source_ids = proposed_context, proposed_sources

        return {
            "query": query,
            "candidate_ids": sorted(candidates),
            "selected_ids": selected_ids,
            "source_ids": source_ids,
            "context": context,
            "context_hash": sha256(context.encode("utf-8")).hexdigest(),
            "budget_used": len(context.encode("utf-8")),
            "budget_unit": "utf8_bytes",
            "seeds": seeds,
            "ranked": ranked,
            "skipped": skipped,
            "injected_ids": [],
            "cited_ids": [],
            "feedback_origin": "retrieval_simulation",
            "pre_step": run["support_step"],
            "encoder_model": getattr(self.encoder, "model_id", type(self.encoder).__name__),
            "context_tokens": count_tokens(context, self.config.tokenizer_sha256) if self.config.budget_tokens is not None else None,
        }

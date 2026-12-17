"""Behavioral checks for the local prototype, not evidence of model quality.

Controlled vectors below deliberately isolate graph behavior from language
encoding. All databases are temporary; no external API is used.
"""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import sqlite3

import numpy as np

from associative_memory.config import Config
from associative_memory.retrieval import Retriever, build_context
from associative_memory.store import Store


class ControlledEncoder:
    model_id = "controlled-vectors-for-unit-tests-only"

    def __init__(self, vectors):
        self.vectors = {key: np.asarray(value, dtype=float) for key, value in vectors.items()}
        self.dimension = len(next(iter(self.vectors.values())))

    def encode(self, text):
        for key, vector in self.vectors.items():
            if key in text:
                norm = np.linalg.norm(vector)
                return vector.copy() if norm == 0 else vector / norm
        return np.zeros(self.dimension)

    def encode_many(self, texts):
        return np.asarray([self.encode(text) for text in texts])


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Store(Path(self.tmp.name) / "test.sqlite")
        self.addCleanup(self.db.close)
        self.cfg = Config(direct_k=3, seed_k=1, max_selected_nodes=2, budget_bytes=10000)
        self.encoder = ControlledEncoder({
            "NOTE_A": [1, 0, 0],
            "NOTE_B": [.3, np.sqrt(.91), 0],
            "NOTE_C": [.45, 0, np.sqrt(.7975)],
            "NOTE_D": [0, 0, 1],
            "QUERY_A": [1, 0, 0],
            "QUERY_SUPPORT": [1.3, np.sqrt(.91), 0],
            "QUERY_ZERO": [0, 0, 0],
        })

    def add_node(self, key, namespace="case", source=None, raw_content=None, status="active"):
        source_id = source or "raw_" + key
        if source is None:
            self.db.add_raw({
                "namespace_id": namespace, "interaction_id": source_id,
                "content": raw_content or f"Original evidence for {key}: 这是一条完整原文。",
                "speaker_id": "speaker_one", "speaker_role": "person",
            })
        self.db.add_node({
            "namespace_id": namespace, "memory_id": key,
            "content": "NOTE_" + key.upper(), "source_ids": [source_id],
            "index_status": status,
        })

    def fixture(self, keys="abcd", namespace="case"):
        for key in keys:
            self.add_node(key, namespace)

    def edge(self, first, second, score=.9, relation="same_entity", status="active", namespace="case"):
        self.db.add_semantic_edge({
            "namespace_id": namespace, "node_lo": first, "node_hi": second,
            "relation_type": relation, "semantic_score": score,
            "evidence_ids": self.db.get_node(namespace, first)["source_ids"],
            "status": status,
        })

    def make_run(self, run_id="dynamic", mode="dynamic", cfg=None, namespace="case"):
        config = cfg or self.cfg
        self.db.create_run(run_id, namespace, mode, config.to_dict())
        return Retriever(self.db, self.encoder, config)

    def event(self, run_id, selected, event_id="e1", phase="support", candidates=None):
        run = self.db.get_run(run_id)
        namespace = run["namespace_id"]
        sources = {x["interaction_id"]: x for x in self.db.list_raw(namespace)}
        raw = run["mode"] == "raw"
        getter = self.db.get_raw if raw else self.db.get_node
        records = [getter(namespace, key) for key in selected]
        context, source_ids = build_context(records, sources, raw_mode=raw)
        return {
            "event_id": event_id, "phase": phase, "query": "unit test support",
            "selected_ids": list(selected), "candidate_ids": list(candidates or selected),
            "source_ids": source_ids, "context": context,
            "context_hash": sha256(context.encode("utf-8")).hexdigest(),
            "budget_used": len(context.encode("utf-8")), "budget_unit": "utf8_bytes",
            "injected_ids": [], "cited_ids": [],
            "feedback_origin": "retrieval_simulation", "pre_step": run["support_step"],
        }

    def test_raw_evidence_is_immutable_but_identical_import_is_idempotent(self):
        record = {"namespace_id": "case", "interaction_id": "r", "content": "original"}
        self.db.add_raw(record)
        self.db.add_raw(record)
        with self.assertRaises(ValueError):
            self.db.add_raw({**record, "content": "rewritten"})
        self.assertEqual(self.db.get_raw("case", "r")["content"], "original")
        self.assertEqual(len(self.db.list_raw("case")), 1)

    def test_sources_and_edge_endpoints_must_belong_to_namespace(self):
        self.add_node("a", "case")
        self.add_node("b", "other")
        with self.assertRaises((ValueError, KeyError)):
            self.db.add_node({"namespace_id": "case", "memory_id": "bad",
                              "content": "bad", "source_ids": ["raw_b"]})
        with self.assertRaises((ValueError, KeyError)):
            self.edge("a", "b", namespace="case")
        self.assertEqual([n["memory_id"] for n in self.db.list_nodes("case")], ["a"])

    def test_invalid_semantic_edges_leave_no_partial_rows(self):
        self.fixture("ab")
        for score in [float("nan"), float("inf"), -0.1, 1.01]:
            with self.subTest(score=score), self.assertRaises(ValueError):
                self.edge("a", "b", score=score)
        with self.assertRaises(ValueError):
            self.edge("a", "a")
        with self.assertRaises(ValueError):
            self.edge("a", "b", relation="invented_relation")
        self.assertEqual(self.db.list_semantic_edges("case"), [])

    def test_runs_freeze_corpus_and_reject_changed_reused_identity(self):
        self.fixture("ab")
        self.make_run()
        self.db.create_run("dynamic", "case", "dynamic", self.cfg.to_dict())
        with self.assertRaises(ValueError):
            self.db.create_run("dynamic", "case", "static", self.cfg.to_dict())
        with self.assertRaises(ValueError):
            self.db.add_node({"namespace_id": "case", "memory_id": "new",
                              "content": "new", "source_ids": ["raw_a"]})
        with self.assertRaises(ValueError):
            self.db.add_raw({"namespace_id": "case", "interaction_id": "new", "content": "new"})
        with self.assertRaises(ValueError):
            self.edge("a", "b")

    def test_zero_usage_history_matches_static_retrieval_exactly(self):
        self.fixture()
        self.edge("a", "b")
        config = replace(self.cfg, direct_k=1)
        static = self.make_run("static", "static", config)
        dynamic = self.make_run("dynamic", "dynamic", config)
        left = static.retrieve("static", "QUERY_A")
        right = dynamic.retrieve("dynamic", "QUERY_A")
        self.assertEqual(left, right)

    def test_expansion_is_strictly_one_hop(self):
        self.fixture("abc")
        self.edge("a", "b")
        self.edge("b", "c")
        retriever = self.make_run("static", "static", replace(self.cfg, direct_k=1))
        result = retriever.retrieve("static", "QUERY_A")
        self.assertEqual(result["seeds"], ["a"])
        self.assertEqual(set(result["candidate_ids"]), {"a", "b"})
        self.assertNotIn("c", result["selected_ids"])

    def test_multiple_relation_types_do_not_consume_extra_neighbor_slots(self):
        self.fixture("abc")
        self.edge("a", "b", .9, "same_entity")
        self.edge("a", "b", .8, "same_event")
        self.edge("a", "c", .7)
        config = replace(self.cfg, direct_k=1, semantic_degree_cap=2)
        retriever = self.make_run("static", "static", config)
        result = retriever.retrieve("static", "QUERY_A")
        self.assertEqual(set(result["candidate_ids"]), {"a", "b", "c"})
        b = next(row for row in result["ranked"] if row["memory_id"] == "b")
        self.assertAlmostEqual(b["association_score"], .9)

    def test_uncertain_rejected_and_low_score_edges_do_not_propagate(self):
        self.fixture()
        self.edge("a", "b", 1, status="uncertain")
        self.edge("a", "c", .2)
        self.edge("a", "d", 1, status="rejected")
        retriever = self.make_run("static", "static", replace(self.cfg, direct_k=1))
        self.assertEqual(retriever.retrieve("static", "QUERY_A")["candidate_ids"], ["a"])

    def test_zero_query_vector_creates_no_graph_seeds(self):
        self.fixture("ab")
        self.edge("a", "b")
        retriever = self.make_run("static", "static", replace(self.cfg, direct_k=1))
        result = retriever.retrieve("static", "QUERY_ZERO")
        self.assertEqual(result["seeds"], [])
        self.assertEqual(result["candidate_ids"], ["a"])

    def test_full_source_is_deduplicated_and_actual_bytes_are_counted(self):
        self.db.add_raw({"namespace_id": "case", "interaction_id": "shared",
                         "content": "ORIGINAL_SHARED_SENTENCE 原始证据必须保留"})
        self.add_node("a", source="shared")
        self.add_node("b", source="shared")
        retriever = self.make_run("vector", "vector")
        result = retriever.retrieve("vector", "QUERY_SUPPORT")
        self.assertEqual(set(result["selected_ids"]), {"a", "b"})
        self.assertEqual(result["source_ids"], ["shared"])
        self.assertEqual(result["context"].count("ORIGINAL_SHARED_SENTENCE"), 1)
        self.assertEqual(result["budget_unit"], "utf8_bytes")
        self.assertEqual(result["budget_used"], len(result["context"].encode("utf-8")))
        self.assertEqual(result["injected_ids"], [])

    def test_over_budget_high_ranked_packet_is_skipped_without_truncation(self):
        self.add_node("a", raw_content="BIG_SOURCE " + "大" * 4000)
        self.add_node("b", raw_content="SMALL_COMPLETE_SOURCE")
        source_map = {r["interaction_id"]: r for r in self.db.list_raw("case")}
        one_context, _ = build_context([self.db.get_node("case", "b")], source_map)
        config = replace(self.cfg, direct_k=2, budget_bytes=len(one_context.encode("utf-8")))
        retriever = self.make_run("vector", "vector", config)
        result = retriever.retrieve("vector", "QUERY_A")
        self.assertEqual(result["selected_ids"], ["b"])
        self.assertEqual(result["context"], one_context)
        self.assertIn("SMALL_COMPLETE_SOURCE", result["context"])
        self.assertNotIn("BIG_SOURCE", result["context"])
        self.assertEqual(result["budget_used"], config.budget_bytes)
        self.assertIn("a", [row["memory_id"] for row in result["skipped"]])

    def test_packet_that_is_one_byte_too_large_is_not_selected(self):
        self.fixture("a")
        context, _ = build_context([self.db.get_node("case", "a")],
                                   {"raw_a": self.db.get_raw("case", "raw_a")})
        config = replace(self.cfg, budget_bytes=len(context.encode("utf-8")) - 1)
        result = self.make_run("vector", "vector", config).retrieve("vector", "QUERY_A")
        self.assertEqual(result["selected_ids"], [])
        self.assertEqual(result["context"], "")

    def test_only_final_selection_updates_and_no_content_edge_is_invented(self):
        self.fixture("abc")
        retriever = self.make_run()
        result = retriever.retrieve("dynamic", "QUERY_SUPPORT")
        self.assertEqual(set(result["selected_ids"]), {"a", "b"})
        self.assertIn("c", result["candidate_ids"])
        self.db.record_event("dynamic", {**result, "phase": "support", "event_id": "support"})
        edges = self.db.list_usage_edges("dynamic")
        self.assertEqual([(e["node_lo"], e["node_hi"]) for e in edges], [("a", "b")])
        self.assertEqual(self.db.list_semantic_edges("case"), [])

    def test_feedback_retry_is_idempotent_and_conflicting_retry_rejected(self):
        self.fixture("ab")
        self.make_run()
        event = self.event("dynamic", ["a", "b"])
        first = self.db.record_event("dynamic", event)
        state = self.db.state_hash("case", "dynamic")
        self.assertEqual(first, self.db.record_event("dynamic", event))
        self.assertEqual(first, self.db.record_event("dynamic", first))
        self.assertEqual(state, self.db.state_hash("case", "dynamic"))
        self.assertEqual(self.db.get_run("dynamic")["support_step"], 1)
        with self.assertRaises(ValueError):
            self.db.record_event("dynamic", {**event, "query": "different request"})
        self.assertEqual(len(self.db.list_events("dynamic")), 1)

    def test_stale_and_invalid_events_have_no_partial_effect(self):
        self.fixture("ab")
        self.make_run()
        stale = self.event("dynamic", ["a", "b"], "stale")
        self.db.record_event("dynamic", self.event("dynamic", ["a", "b"], "valid"))
        state = self.db.state_hash("case", "dynamic")
        with self.assertRaises(ValueError):
            self.db.record_event("dynamic", stale)
        invalid = self.event("dynamic", ["a", "b"], "invalid")
        invalid["candidate_ids"].append("missing")
        invalid["selected_ids"].append("missing")
        with self.assertRaises((ValueError, KeyError)):
            self.db.record_event("dynamic", invalid)
        self.assertEqual(state, self.db.state_hash("case", "dynamic"))
        self.assertEqual(self.db.get_run("dynamic")["support_step"], 1)
        self.assertEqual(len(self.db.list_events("dynamic")), 1)
        self.assertIsNone(self.db.get_event("dynamic", "invalid"))

    def test_fabricated_evidence_and_fake_actual_usage_are_rejected(self):
        self.fixture("ab")
        self.make_run()
        state = self.db.state_hash("case", "dynamic")
        for change in [{"context": "[source raw_a] invented"}, {"source_ids": ["raw_a"]},
                       {"injected_ids": ["a"]}, {"budget_unit": "model_tokens"}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.record_event("dynamic", {**self.event("dynamic", ["a", "b"]), **change})
        self.assertEqual(state, self.db.state_hash("case", "dynamic"))
        self.assertEqual(self.db.list_events("dynamic"), [])

    def test_mid_transaction_failure_rolls_back_earlier_pair_writes(self):
        self.fixture("abc")
        self.make_run(cfg=replace(self.cfg, max_selected_nodes=3))
        before = self.db.state_hash("case", "dynamic")
        # AB and AC are inserted before BC; abort the third insertion to verify
        # a real rollback, rather than merely testing pre-write validation.
        self.db.conn.executescript("""
            CREATE TEMP TRIGGER fail_third_pair BEFORE INSERT ON usage_edges
            WHEN NEW.node_lo = 'b' AND NEW.node_hi = 'c'
            BEGIN SELECT RAISE(ABORT, 'test injected write failure'); END;
        """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.record_event("dynamic", self.event("dynamic", ["a", "b", "c"]))
        self.assertEqual(before, self.db.state_hash("case", "dynamic"))
        self.assertEqual(self.db.list_usage_edges("dynamic"), [])
        self.assertEqual(self.db.list_events("dynamic"), [])
        self.assertEqual(self.db.get_run("dynamic")["support_step"], 0)

    def test_unvisited_edge_decays_by_global_support_clock_without_read_mutation(self):
        self.fixture()
        config = replace(self.cfg, retention=.5, learning_rate=.4)
        self.make_run(cfg=config)
        self.db.record_event("dynamic", self.event("dynamic", ["a", "b"], "first"))
        self.db.record_event("dynamic", self.event("dynamic", ["c", "d"], "second"))
        before = self.db.state_hash("case", "dynamic")
        raw = self.db.list_usage_edges("dynamic", effective=False)
        eff = self.db.list_usage_edges("dynamic", effective=True)
        self.assertAlmostEqual(raw[0]["weight"], .4)
        self.assertAlmostEqual(eff[0]["weight"], .2)
        self.assertEqual(raw[0]["last_update_step"], 1)
        self.assertEqual(eff, self.db.list_usage_edges("dynamic", effective=True))
        self.assertEqual(before, self.db.state_hash("case", "dynamic"))

    def test_empty_support_advances_clock_and_weight_is_bounded(self):
        self.fixture("ab")
        config = replace(self.cfg, retention=1, learning_rate=.75)
        self.make_run(cfg=config)
        self.db.record_event("dynamic", self.event("dynamic", ["a", "b"], "one"))
        self.db.record_event("dynamic", self.event("dynamic", ["a", "b"], "two"))
        self.db.record_event("dynamic", self.event("dynamic", [], "empty"))
        edge = self.db.list_usage_edges("dynamic")[0]
        self.assertEqual(edge["weight"], 1)
        self.assertEqual(edge["coactivation_count"], 2)
        self.assertEqual(self.db.get_run("dynamic")["support_step"], 3)

    def test_frozen_queries_are_order_independent_and_do_not_change_state(self):
        self.fixture("abc")
        retriever = self.make_run()
        self.db.record_event("dynamic", self.event("dynamic", ["a", "b"], "support"))
        before = self.db.state_hash("case", "dynamic")
        original = {q: retriever.retrieve("dynamic", q) for q in ["QUERY_A", "QUERY_SUPPORT"]}
        for n, q in enumerate(["QUERY_SUPPORT", "QUERY_A", "QUERY_A"]):
            result = retriever.retrieve("dynamic", q)
            self.assertEqual(result, original[q])
            self.db.record_event("dynamic", {**result, "event_id": f"q{n}", "phase": "query"})
        self.assertEqual(before, self.db.state_hash("case", "dynamic"))
        self.assertEqual(self.db.get_run("dynamic")["support_step"], 1)

    def test_support_in_static_and_raw_modes_never_learns(self):
        self.fixture("ab")
        for mode in ["raw", "vector", "static"]:
            self.make_run(mode, mode)
            ids = ["raw_a", "raw_b"] if mode == "raw" else ["a", "b"]
            before = self.db.state_hash("case", mode)
            self.db.record_event(mode, self.event(mode, ids))
            self.assertEqual(self.db.get_run(mode)["support_step"], 0)
            self.assertEqual(self.db.list_usage_edges(mode), [])
            self.assertEqual(before, self.db.state_hash("case", mode))

    def test_run_and_namespace_usage_state_is_isolated(self):
        self.fixture("ab", "case")
        self.fixture("ab", "other")
        self.make_run("left", namespace="case")
        self.make_run("right", namespace="other")
        self.make_run("same_corpus", namespace="case")
        self.db.record_event("left", self.event("left", ["a", "b"]))
        self.assertEqual(self.db.list_usage_edges("right"), [])
        self.assertEqual(self.db.list_usage_edges("same_corpus"), [])
        with self.assertRaises(ValueError):
            self.db.state_hash("other", "left")

    def test_snapshot_reopens_with_same_state_and_refuses_overwrite(self):
        self.fixture("ab")
        self.make_run()
        self.db.record_event("dynamic", self.event("dynamic", ["a", "b"]))
        dest = Path(self.tmp.name) / "snapshot.sqlite"
        self.db.backup(dest)
        with Store(dest) as restored:
            self.assertEqual(restored.state_hash("case", "dynamic"),
                             self.db.state_hash("case", "dynamic"))
        before = dest.read_bytes()
        with self.assertRaises(FileExistsError):
            self.db.backup(dest)
        self.assertEqual(dest.read_bytes(), before)

    def test_controlled_usage_only_edge_changes_reachable_ranking(self):
        # This is an algebraic mechanism check, not a benchmark/model claim.
        self.fixture("abc")
        config = replace(self.cfg, direct_k=2, beta_usage=1, learning_rate=.8, retention=1)
        retriever = self.make_run(cfg=config)
        cold = retriever.retrieve("dynamic", "QUERY_A")
        self.assertEqual(cold["selected_ids"], ["a", "c"])
        support = retriever.retrieve("dynamic", "QUERY_SUPPORT")
        self.assertEqual(set(support["selected_ids"]), {"a", "b"})
        self.db.record_event("dynamic", {**support, "phase": "support", "event_id": "s"})
        warm = retriever.retrieve("dynamic", "QUERY_A")
        self.assertEqual(warm["selected_ids"], ["b", "a"])
        b = next(item for item in warm["ranked"] if item["memory_id"] == "b")
        self.assertFalse(b["direct"])
        self.assertAlmostEqual(b["usage_score"], .8)
        self.assertEqual(self.db.list_semantic_edges("case"), [])

    def test_run_configuration_cannot_be_silently_changed_at_retrieval(self):
        self.fixture("a")
        self.make_run()
        with self.assertRaises(ValueError):
            Retriever(self.db, self.encoder, replace(self.cfg, budget_bytes=100)).retrieve("dynamic", "QUERY_A")

    def test_contextual_usage_combines_support_only_and_refreshes_after_commit(self):
        self.fixture('abc')
        cfg = replace(self.cfg, usage_ranking='contextual', direct_k=2, beta_usage=.5)
        engine = self.make_run(cfg=cfg)
        self.assertEqual(engine.retrieve('dynamic','QUERY_A')['selected_ids'],['a','c'])
        self.db.record_event('dynamic',dict(self.event('dynamic','ab',phase='public_test'),query='QUERY_A'))
        self.assertEqual(self.db.support_selections('dynamic'),[])
        self.db.record_event('dynamic',dict(self.event('dynamic','ab','s1'),query='unrelated'))
        self.assertEqual(engine.retrieve('dynamic','QUERY_A')['selected_ids'],['a','c'])
        self.db.record_event('dynamic',dict(self.event('dynamic','ab','s2'),query='QUERY_A'))
        before = self.db.state_hash('case','dynamic')
        warm = engine.retrieve('dynamic','QUERY_A')
        self.assertEqual(warm['selected_ids'],['a','b'])
        self.assertEqual(warm['ranked'][1]['paths'][0]['events'],['s2'])
        self.assertEqual(self.db.state_hash('case','dynamic'),before)
        self.assertEqual(engine.retrieve('dynamic','QUERY_A'),warm)


if __name__ == "__main__":
    unittest.main()

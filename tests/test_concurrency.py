"""Real two-connection regressions for retrieval snapshot consistency."""

from contextlib import contextmanager
import sqlite3
import tempfile
import unittest
from pathlib import Path

from associative_memory.config import Config
from associative_memory.embedding import LexicalEncoder, representation
from associative_memory.retrieval import Retriever, build_context
from associative_memory.store import Store


class SnapshotConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "memory.sqlite"
        self.reader = Store(self.path)
        # Permit the second connection to commit while the reader holds its
        # old snapshot. No threads or timing-sensitive sleeps are necessary.
        self.reader.conn.execute("PRAGMA journal_mode=WAL")
        for identity in ("1", "2"):
            self.reader.add_raw({"namespace_id": "n", "interaction_id": "r" + identity,
                                 "content": "shared fact " + identity})
            self.reader.add_node({"namespace_id": "n", "memory_id": "m" + identity,
                                  "content": "shared fact " + identity, "source_ids": ["r" + identity]})
        self.config = Config(retention=0.5, learning_rate=0.9, max_weight=1.0, budget_bytes=2000)
        self.reader.create_run("d", "n", "dynamic", self.config.to_dict())
        self.writer = Store(self.path)
        self.reader.record_event("d", self.event("support1", 0))

    def tearDown(self):
        self.writer.close()
        self.reader.close()
        self.temp.cleanup()

    def event(self, identity, step):
        nodes = self.reader.list_nodes("n")
        sources = {row["interaction_id"]: row for row in self.reader.list_raw("n")}
        context, source_ids = build_context(nodes, sources)
        return {"event_id": identity, "phase": "support", "query": "shared",
                "selected_ids": ["m1", "m2"], "candidate_ids": ["m1", "m2"],
                "context": context, "source_ids": source_ids, "pre_step": step}

    @contextmanager
    def commit_between_reads(self):
        """Commit step 2 immediately after the reader observes step 1."""
        original = self.reader.get_run
        second = self.event("support2", 1)
        committed = False

        def interleave(run_id):
            nonlocal committed
            old = original(run_id)
            if not committed:
                self.writer.record_event("d", second)
                committed = True
            return old

        self.reader.get_run = interleave
        try:
            yield
        finally:
            self.reader.get_run = original

    def test_effective_weight_uses_same_snapshot_as_step(self):
        with self.commit_between_reads():
            edges = self.reader.list_usage_edges("d")
        self.assertAlmostEqual(edges[0]["weight"], 0.9)
        self.assertEqual(edges[0]["last_update_step"], 1)
        self.assertEqual(self.reader.get_run("d")["support_step"], 2)
        self.assertAlmostEqual(self.reader.list_usage_edges("d")[0]["weight"], 1.0)

    def test_export_keeps_run_and_usage_in_same_snapshot(self):
        before = self.reader.export_state("n", "d")
        with self.commit_between_reads():
            during = self.reader.export_state("n", "d")
        self.assertEqual(during, before)
        self.assertNotEqual(self.reader.export_state("n", "d"), before)

    def test_state_hash_keeps_run_and_usage_in_same_snapshot(self):
        before = self.reader.state_hash("n", "d")
        with self.commit_between_reads():
            during = self.reader.state_hash("n", "d")
        self.assertEqual(during, before)
        self.assertNotEqual(self.reader.state_hash("n", "d"), before)

    def test_retrieval_uses_one_snapshot_and_stale_feedback_is_rejected(self):
        encoder = LexicalEncoder([representation(n) for n in self.reader.list_nodes("n")])
        retriever = Retriever(self.reader, encoder, self.config)
        before = retriever.retrieve("d", "shared")
        with self.commit_between_reads():
            during = retriever.retrieve("d", "shared")
        self.assertEqual(during, before)
        self.assertEqual(during["pre_step"], 1)
        with self.assertRaises(ValueError):
            self.reader.record_event("d", during | {"event_id": "stale", "phase": "support"})
        self.assertEqual(self.reader.get_run("d")["support_step"], 2)

    def test_nested_snapshot_preserves_outer_transaction(self):
        with self.reader.read_snapshot():
            self.assertTrue(self.reader.conn.in_transaction)
            with self.reader.read_snapshot():
                self.reader.list_usage_edges("d")
            self.assertTrue(self.reader.conn.in_transaction)
        self.assertFalse(self.reader.conn.in_transaction)

    def test_read_snapshot_blocks_writes_and_restores_connection(self):
        with self.assertRaises(sqlite3.OperationalError):
            with self.reader.read_snapshot():
                self.reader.conn.execute("UPDATE runs SET support_step=999 WHERE run_id='d'")
        self.assertFalse(self.reader.conn.in_transaction)
        self.assertEqual(self.reader.conn.execute("PRAGMA query_only").fetchone()[0], 0)
        self.assertEqual(self.reader.get_run("d")["support_step"], 1)
        # The connection is still able to commit legitimate feedback afterwards.
        self.reader.record_event("d", self.event("support2", 1))
        self.assertEqual(self.reader.get_run("d")["support_step"], 2)

    def test_existing_write_transaction_is_reused_not_committed(self):
        self.reader.conn.execute("BEGIN IMMEDIATE")
        try:
            with self.reader.read_snapshot():
                self.reader.get_run("d")
            self.assertTrue(self.reader.conn.in_transaction)
            self.assertEqual(self.reader.conn.execute("PRAGMA query_only").fetchone()[0], 0)
        finally:
            self.reader.conn.rollback()


if __name__ == "__main__":
    unittest.main()

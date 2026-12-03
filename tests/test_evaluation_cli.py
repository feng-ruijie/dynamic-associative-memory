import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from associative_memory.cli import main
from associative_memory.embedding import LexicalEncoder
from associative_memory.evaluation import evidence_metrics


class EvaluationTests(unittest.TestCase):
    def test_missing_negative_annotations_are_unknown_not_zero(self):
        result=dict(source_ids=['r1'],budget_used=5,selected_ids=['m1'])
        self.assertIsNone(evidence_metrics(result,{'evidence_sets':[['r1']]})['irrelevant_evidence_fraction'])
        self.assertEqual(evidence_metrics(result,{'irrelevant_source_ids':[]})['irrelevant_evidence_fraction'],0)

    def test_alternative_sufficient_evidence_and_missing_labels(self):
        result = dict(source_ids=["r1", "r2"], budget_used=13, selected_ids=["m1"])
        metrics = evidence_metrics(result, {"evidence_sets": [["r3"], ["r1", "r2"]]})
        self.assertEqual(metrics["evidence_recall"], 1)
        self.assertEqual(metrics["all_evidence_success"], 1)
        self.assertIsNone(evidence_metrics(result, {})["evidence_recall"])

    def test_query_cannot_grow_encoder_vocabulary(self):
        encoder = LexicalEncoder(["Atlas release Friday", "会议认识小林"])
        before = dict(encoder.vocabulary)
        self.assertEqual(float(encoder.encode("never_seen_word").sum()), 0)
        self.assertEqual(encoder.vocabulary, before)
        self.assertGreater(float(encoder.encode("会议") @ encoder.encode("会议认识小林")), 0)

    def test_complete_cli_repeat_and_na_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                for name in ("a", "b"):
                    self.assertEqual(main(["demo", "--orders", "1", "--output", str(temp/name)]), 0)
            self.assertEqual(json.loads((temp/"a/summary.json").read_text(encoding="utf-8")),
                             json.loads((temp/"b/summary.json").read_text(encoding="utf-8")))
            checks = json.loads((temp/"a/checks.json").read_text(encoding="utf-8"))
            self.assertTrue(all(check["passed"] for check in checks))
            root = Path(__file__).resolve().parents[1]
            labels = json.loads((root/"data/demo/evaluation.json").read_text(encoding="utf-8"))
            for queries in labels["namespaces"].values():
                for query in queries:
                    query["evidence_sets"] = []
            path = temp/"unlabeled.json"
            path.write_text(json.dumps(labels,ensure_ascii=False),encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["demo", "--orders", "1", "--labels", str(path), "--output", str(temp/"na")]), 0)
            self.assertIn("N/A", (temp/"na/report.txt").read_text(encoding="utf-8"))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["demo", "--output", str(temp/"a")]), 2)

    def test_nonexistent_query_database_is_not_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"missing.sqlite"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["query", "--db", str(path), "--run-id", "r", "--text", "问题"]), 2)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()

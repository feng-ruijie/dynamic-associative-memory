import json
from pathlib import Path
import tempfile
import unittest

from associative_memory.report import write_report
import test_run_validation as validation_fixtures


class ReportTests(unittest.TestCase):
    def test_all_cases_and_untrusted_model_text_are_escaped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture=validation_fixtures.RunValidationTests()
            labels,manifest,rows=fixture.fixture(root)
            for row in rows:
                row['answer']['answer']='<script>alert(1)</script>'
                row['answer']['source_ids']=['r']
                row['retrieval'].update(source_ids=['r'],context='<script>source</script>',ranked=[])
                row['metrics']=dict(evidence_recall=1,all_evidence_success=1,exact_match=0,char_f1=0)
            fixture.write(root,manifest,rows)
            result=write_report(root,labels).read_text(encoding='utf-8')
            self.assertNotIn('<script>',result)
            self.assertIn('&lt;script&gt;',result)
            self.assertEqual(result.count('<h4>'),4)
            self.assertIn('不是 LoCoMo 官方分数',result)

    def test_stale_official_scores_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture=validation_fixtures.RunValidationTests();labels,manifest,rows=fixture.fixture(root)
            for row in rows:row['metrics']={}
            fixture.write(root,manifest,rows)
            (root/'official_scores.json').write_text(json.dumps({'completion_checked':True,'results_sha256':'old'}),encoding='utf-8')
            with self.assertRaises(ValueError):write_report(root,labels)


if __name__=='__main__':unittest.main()

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from associative_memory.run_validation import load_completed_run, verify_unused_build
from associative_memory.config import Config
from associative_memory.store import Store


class RunValidationTests(unittest.TestCase):
    def fixture(self, root):
        labels=root/'labels.json'
        labels.write_text(json.dumps({'namespaces':{'n':[{'query_id':'q','query':'question','answers':['answer']} ]}}),encoding='utf-8')
        manifest={'labels_sha256':sha256(labels.read_bytes()).hexdigest(),'config':{'budget_tokens':100}}
        rows=[dict(namespace_id='n',query_id='q',question='question',mode=mode,answer={'answer':'answer'},retrieval={'context_tokens':50})
              for mode in ('raw','vector','static','dynamic')]
        return labels,manifest,rows

    def write(self,root,manifest,rows):
        (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        (root/'results.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')

    def test_partial_duplicate_or_changed_question_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);labels,manifest,rows=self.fixture(root)
            self.write(root,manifest,rows)
            self.assertEqual(len(load_completed_run(root,labels)[2]),4)
            for bad in (rows[:-1],rows+[rows[0]], [dict(rows[0],question='another')]+rows[1:]):
                self.write(root,manifest,bad)
                with self.assertRaises(ValueError):load_completed_run(root,labels)

    def test_missing_manifest_changed_labels_and_budget_overflow_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);labels,manifest,rows=self.fixture(root)
            with self.assertRaises(ValueError):load_completed_run(root,labels)
            bad=deepcopy(rows);bad[0]['retrieval']['context_tokens']=101
            self.write(root,manifest,bad)
            with self.assertRaises(ValueError):load_completed_run(root,labels)
            self.write(root,manifest,rows)
            labels.write_text(labels.read_text(encoding='utf-8')+' ',encoding='utf-8')
            with self.assertRaises(ValueError):load_completed_run(root,labels)

    def test_reused_build_must_be_unused_and_have_identical_raw_data(self):
        raw=dict(namespace_id='n',interaction_id='r',content='original')
        system={'namespaces':[{'namespace_id':'n','raw_interactions':[raw]}]}
        with Store(':memory:') as store:
            store.add_raw(raw)
            verify_unused_build(store,system)
            other=deepcopy(system);other['namespaces'][0]['raw_interactions'][0]['content']='changed'
            with self.assertRaises(ValueError):verify_unused_build(store,other)
            store.create_run('r','n','raw',Config().to_dict())
            with self.assertRaises(ValueError):verify_unused_build(store,system)


if __name__=='__main__':unittest.main()

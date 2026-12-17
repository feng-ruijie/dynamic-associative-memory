"""Focused tests for the intervention logic, independent of score reports."""
import math
import unittest
from collections import Counter
from scripts.association_final.trial import N,schedule,blocks,expected
from scripts.association_final.balance import schedule_three
from scripts.association_final.dispositions import dispositions
from scripts.association_final.safe_results import RETAIN,LIMITED


class FixedExposureTests(unittest.TestCase):
    def test_same_marginals(self):
        for i in range(50):
            order=schedule(i,"task_script","cue")
            self.assertEqual(sorted(order),list(range(N)))
            self.assertEqual(order[0],9)
            before=set()
            for k in range(N+1):
                events=blocks(order,k,"a","b")
                self.assertEqual(len(events),20)
                self.assertEqual(Counter(x for e in events for x in e),{"a":10,"b":10})
                together={j for j,e in enumerate(events) if len(e)==2}
                self.assertEqual(len(together),k)
                self.assertTrue(before<=together)
                if k:
                    self.assertIn(19,together)
                before=together

    def test_replication_without_empty_slots(self):
        for k in range(N+1):
            order=schedule(31,"source_preset","a")
            main=blocks(order,k,"a","b")
            swap=schedule_three(order,k,"a","b","c")
            self.assertEqual(Counter(x for e in swap for x in e),{"a":10,"b":10,"c":10})
            self.assertEqual(Counter(map(len,swap)),{1:10,2:10})
            self.assertEqual(expected(main,"a","b"),expected(swap,"a","b"))
            self.assertEqual(expected(swap,"a","c"),0.)

    def test_weight_boundary_and_reversal(self):
        slots=[["a","b"]]*10
        w=expected(slots,"a","b")
        self.assertAlmostEqual(w,.1*(1-.98**10)/.02)
        for n in range(16):
            new=slots+[["a","c"]]*n
            self.assertAlmostEqual(expected(new,"a","b"),w*.98**n)
            self.assertEqual(expected(new,"a","c")>expected(new,"a","b"),n>=9)
            self.assertLessEqual(expected(new,"a","c"),1.)
            old=sum(.8**(i+n) for i in range(10))
            fresh=sum(.8**i for i in range(n))
            self.assertEqual(fresh>old,n>=3)

    def test_catalog_coverage(self):
        records=dispositions()
        self.assertEqual(set(records),{f"R{i:02}" for i in range(1,72)}|{f"S{i:02}" for i in range(1,45)})
        self.assertEqual(RETAIN,{name for name,r in records.items() if r[0]=="保留"})
        self.assertEqual(LIMITED,{name for name,r in records.items() if r[0]=="限定"})
        for ref in ("R12","R23","R52","R54","R57","R67"):
            self.assertEqual(records[ref][0],"隔离")


if __name__=="__main__":
    unittest.main()

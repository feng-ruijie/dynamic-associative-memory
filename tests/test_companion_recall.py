from unittest import TestCase
import numpy as np
from associative_memory import companion as cp, peer_recall as pr
from associative_memory.companion_transfer import TransferIndex, LABELS
from associative_memory.companion_memory import CompanionMemory
from scripts.companion_study.collect import decode


class TestChangeHistory(TestCase):
    def test_parse_metadata_in_ancestry_order(self):
        raw=(b'\x1e'+b'b'*40+b'\0'+b'12\0\nM\x00abc def.py\0'+
             b'\x1e'+b'a'*40+b'\0'+b'16\0\nD\x00x\0A\x00q\np\0')
        rows=decode(raw)
        self.assertEqual([r[1] for r in rows],[16,12])
        self.assertEqual(rows[0][2],[['D','x'],['A','q\np']])
        self.assertEqual(rows[1][2],[['M','abc def.py']])

    def test_remove_and_restore(self):
        g=cp.CompanionGraph(window=4)
        g.observe(['A','B','B'],day=0)
        g.observe(['C'],day=1,deleted=['B'])
        self.assertNotIn('B',g._linked('A'))
        g.observe(['B'],day=2)
        self.assertNotIn('B',g._linked('A'))
        self.assertNotIn('A',g._linked('B'))
        g.observe(['B','A'],day=2)
        self.assertEqual(g._linked('A')['B'],[3])
        g.observe(['C'],day=3)
        self.assertEqual(list(g.index['B']),[2,3])
        for day in range(4,8):
            g.observe([],day=day)
        self.assertFalse(g.index)

    def test_retries_and_churn(self):
        g=cp.CompanionGraph()
        for t in (0,0,0,1):
            g.observe(['a','b','c'],day=t)
        ids,x=g.describe('a')
        b=x[ids.index('b')]
        self.assertEqual(b[cp.FIELDS.index('count')],4)
        self.assertAlmostEqual(b[cp.FIELDS.index('day_decay')],1.8,places=5)
        self.assertEqual(b[cp.FIELDS.index('days')],2)
        self.assertEqual(b[cp.FIELDS.index('last_together')],1.)
        g.observe(['a'],day=1)
        ids,x=g.describe('a')
        self.assertEqual(x[ids.index('b'),cp.FIELDS.index('last_together')],0.)
        self.assertEqual(g.describe('not_seen')[0],[])

    def test_oversized_bulk_update_never_creates_edges(self):
        g=cp.CompanionGraph(max_width=3)
        g.observe(['first','second'],day=1)
        g.observe(['x','y','z','u'],day=2,deleted=['first'])
        self.assertNotIn('first',g.index)
        self.assertNotIn('u',g.index)
        self.assertEqual(g.tick,2)

    def test_peer_transfer_without_seed(self):
        g=TransferIndex()
        g.observe(['src/parse_a.py','spec/parse_a.py','notes.md'],day=1)
        g.observe(['src/parse_b.py','spec/parse_b.py'],day=2)
        g.observe(['misc/helper.py'],day=3)
        order,x,simple=g.describe('src/parse_c.py')
        self.assertEqual(set(order),set(simple))
        self.assertNotIn('src/parse_c.py',order)
        self.assertEqual(x.shape,(len(order),len(LABELS)))
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(x[order.index('spec/parse_a.py'),LABELS.index('hits')],0)
        self.assertEqual(x[order.index('misc/helper.py'),LABELS.index('hits')],0)
        with self.assertRaises(ValueError):
            g.describe('src/parse_a.py')

    def test_no_self_as_sibling(self):
        idx=pr.PeerIndex()
        idx.observe(['p/a','d/c'],0)
        idx.observe(['p/a','p/b'],1)
        self.assertEqual(idx.extra('p/a',['d/c'])[0,pr.FIELDS.index('hits')],0)
        idx.observe(['p/b','d/c'],2)
        self.assertGreater(idx.extra('p/a',['d/c'])[0,pr.FIELDS.index('hits')],0)

    def test_live_read_only_and_observed_evidence(self):
        agent=CompanionMemory()
        self.assertEqual(agent.suggest('new').method,'warmup')
        for i in range(205):
            agent.observe('r'+str(i),day=i,paths=['src/p'+str(i%10)+'.py','tests/test_p'+str(i%10)+'.py'])
        count=agent.index.graph.tick
        self.assertFalse(agent.observe('r0',day=0,paths=['tests/test_p0.py','src/p0.py']))
        with self.assertRaises(ValueError):
            agent.observe('r0',day=0,paths=['mismatch'])
        known=agent.suggest('src/p1.py')
        self.assertEqual(known.method,'seen')
        self.assertEqual(known,agent.suggest('src/p1.py'))
        self.assertEqual(len(known.suggestions),3)
        self.assertNotIn('src/p1.py',[r.item for r in known.suggestions])
        first=agent.suggest('src/p11.py')
        self.assertEqual(first.method,'new')
        self.assertTrue(all(not item.direct_uses for item in first.suggestions))
        self.assertEqual(agent.index.graph.tick,count)
        self.assertEqual(agent.suggest('src/p2.py',minimum_score=1.).suggestions,())
        with self.assertRaises(ValueError):
            agent.observe('r205',day=205,paths=['x'],deleted=['x'])
        with self.assertRaises(ValueError):
            agent.suggest('x',limit=0)

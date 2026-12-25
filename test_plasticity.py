import random
import unittest
from copy import deepcopy

from adaptation import rates
from plastic_v7 import Game
from plasticity import MODES, Pool
from local_v7 import trial


class PlasticTests(unittest.TestCase):
    key = ('a', 1)

    def trained(self, capacity=200, mode='local'):
        m = Pool(mode,capacity)
        for _ in range(30):
            m.observe(self.key,1)
        return m

    def test_local_thaw(self):
        m = self.trained()
        for _ in range(30):
            m.observe(('b',1),1)
        old, other = m.slots
        rate = m.rate(other)
        self.assertLess(rate,.03)
        m.observe(self.key,-1)
        self.assertGreater(m.rate(old),10*rate)
        self.assertEqual(m.rate(other),rate)
        self.assertGreater(m.explore,.05)

    def test_consolidation_and_return(self):
        m = self.trained()
        old = m.slots[0]
        for _ in range(10):
            m.observe(self.key,-1)
        self.assertEqual(len(m.slots),2)
        self.assertEqual(old.value,1)
        self.assertEqual(m.predict(self.key),-1)
        before = old.surprise
        m.observe(self.key,1)
        self.assertLess(old.surprise,before)
        m.observe(self.key,1)
        self.assertIs(m.winner(self.key),old)

    def test_both_untrusted(self):
        m = self.trained()
        m.observe(self.key,-1)
        a,b = m.slots
        a.confidence = b.confidence = 0
        a.surprise, b.surprise = .99,.95
        self.assertIs(m.winner(self.key),b)

    def test_global_control(self):
        m = self.trained(mode='global')
        old = m.slots[0]
        rate = m.rate(old)
        for y in [1,-1]*5:
            m.observe(('b',1),y)
        self.assertGreater(m.rate(old),rate)

    def test_single_and_small(self):
        for m in (self.trained(1),self.trained(mode='single')):
            for _ in range(6):
                m.observe(self.key,-1)
            self.assertEqual(len(m.slots),1)
            self.assertLess(m.predict(self.key),0)

    def test_capacity_and_index(self):
        for cap in (0,201,1.5):
            with self.assertRaises(ValueError):
                Pool(capacity=cap)
        m = self.trained()
        for i in range(1000):
            m.observe((i,0),1)
            if i%10==0:
                for _ in range(10):
                    m.observe((i,0),1)
                m.observe((i,0),-1)
            self.assertLessEqual(len(m.slots),200)
            cells = [c for group in m.groups.values() for c in group]
            self.assertCountEqual(cells,m.slots)
        self.assertGreater(m.forks,0)
        self.assertGreater(m.evictions,0)

    def test_value_protection(self):
        m = Pool(capacity=2)
        for _ in range(25):
            m.observe(self.key,-1)
            m.observe(('b',0),0)
        m.observe(('c',0),0)
        self.assertEqual(m.predict(self.key),-1)
        self.assertNotIn(('b',0),m.groups)

    def test_bounds(self):
        for mode in MODES:
            m = Pool(mode)
            rng = random.Random(1)
            for _ in range(500):
                m.observe(self.key,rng.uniform(-1,1))
                c = m.winner(self.key)
                self.assertTrue(.025 <= m.rate(c) <= .85)
                self.assertTrue(.05 <= m.explore <= .35)
                self.assertTrue(-1 <= c.value <= 1)
                self.assertTrue(0 <= c.surprise <= 1)

    def test_symmetry_and_read_only_evaluation(self):
        m = Game()
        m.update_game([('.'*9,0)],1)
        before = deepcopy(m.slots[0])
        self.assertEqual(m.best('.'*9),[0,2,6,8])
        self.assertEqual(rates(m,False),rates(m,True)[::-1])
        self.assertEqual(repr(m.slots[0]),repr(before))

    def test_replay(self):
        self.assertEqual(list(trial(3,.1,2)),list(trial(3,.1,2)))

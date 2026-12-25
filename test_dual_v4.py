import unittest
from math import sqrt

from adaptive import probe
from dual_v4 import (AdaptiveFloor, AntiDeadlock, ValueMemory, build, joint, run)
from experiment import START, moves, canonical
from test_adaptive import examples
from test_dual_v3 import set_error


class V4Tests(unittest.TestCase):
    def test_joint_toxicity_selects_lower_and_keeps_passive_feedback(self):
        m = AntiDeadlock(1, 60, 60)
        m.fast.learn(START, 0, 1)
        m.long.learn(START, 0, -1)
        m.long.learn(START, 4, 1)
        set_error(m.fast, 1.1)
        set_error(m.long, 1.3)
        self.assertTrue(joint(m))
        self.assertEqual(m.best(START), [0, 2, 6, 8])
        m.touch(START, 8)
        self.assertEqual(m.counts['fast'], 1)
        m.update_game([(START, 8)], 1)
        self.assertEqual(m.fast.errors[-1], 0)
        self.assertEqual(m.long.errors[-1], 2)
        set_error(m.fast, 1.5)
        self.assertEqual(m.best(START), [4])
        m.touch(START, 4)
        self.assertEqual(m.counts['archive'], 1)

    def test_no_second_fallback(self):
        m = AntiDeadlock(1, 60, 60)
        m.long.learn(START, 4, 1)
        set_error(m.fast, 1.1)
        set_error(m.long, 1.3)
        self.assertEqual(m.best(START), moves(START))
        set_error(m.long, 0.9)
        self.assertEqual(m.best(START), [4])

    def test_impact_weights_physical_actions_and_confidence(self):
        m = ValueMemory(0, 60, 80)
        m.long.learn(START, 0, 1)
        c = m.long.index[START, 0]
        self.assertAlmostEqual(c.impact, (1 - 4/9) * sqrt(1/3))
        before = c.impact
        m.long.learn(START, 0, 1)
        self.assertGreater(c.impact, before)
        m.long.learn(START, 4, 1)
        self.assertAlmostEqual(c.impact, (1 - 5/9) * sqrt(2/4))

    def test_rare_critical_survives_compression(self):
        m = ValueMemory(0, 60, 60)
        # Require two distinguishable actions, even after symmetry reduction.
        pairs = [(b, a) for b, a in examples()
                 if len({canonical(b)[1][i] for i in moves(b)}) >= 2]
        critical = m.key('XX.OO....', 2)
        others = [m.key(*p) for p in pairs if m.key(*p)[0] != critical[0]]
        neutral = others[0]
        for key in [critical] + others[:139]:
            m.long.learn(*key, int(key != neutral))
        m.long.index[neutral].heat = 9999
        self.assertGreater(m.long.index[critical].impact, 0)
        for key in others[140:200]:
            m.fast.learn(*key, 1)
        set_error(m.long, 1.5)
        m.expand_fast()
        self.assertNotIn(neutral, m.long.index)
        self.assertIn(critical, m.long.index)
        self.assertEqual(len(m.long.index), 139)

    def test_adaptive_bounds_and_round_trip(self):
        m = build('v4_adaptive_floor', 4)
        self.assertIsInstance(m, AdaptiveFloor)
        self.assertEqual(m.min_archive, 40)
        keys = [m.key(*pair) for pair in examples()]
        for key in keys[:140]:
            m.long.learn(*key, 1)
        for n, expected in [(140,100), (75,75), (0,40)]:
            for i, cell in enumerate(m.long.slots):
                cell.impact = float(i < n)
            m.update_floor()
            self.assertEqual(m.min_archive, expected)
        set_error(m.long, 1.6)
        for key in keys[140:360]:
            m.learn_key(key, 1)
            m.finish_game()
            self.assert_bounds(m)
        self.assertEqual(len(m.long.slots), 40)
        set_error(m.long, 0.1)
        set_error(m.fast, 0.4)
        for key in list(m.short):
            m.promote(key, 1)
            self.assert_bounds(m)
        self.assertEqual(len(m.long.slots), 140)

    def assert_bounds(self, m):
        m.check_budget()
        self.assertTrue(40 <= m.min_archive <= 100)
        self.assertEqual(len(m.long.slots) + len(m.fast.slots), 200)
        self.assertLessEqual(len(m.long.index) + len(m.short), 200)
        self.assertLessEqual(m.min_archive, len(m.long.slots))

    def test_frozen_diagnostics_and_replay(self):
        m = build('v4_value_core60', 4)
        m.long.learn(START, 4, 1)
        set_error(m.long, 1.5)
        set_error(m.fast, 1.2)
        before = repr((m.counts, m.long.errors, m.long.index))
        probe(m, 'B', 4)
        self.assertEqual(before, repr((m.counts, m.long.errors, m.long.index)))
        cfg = ('v4_adaptive_floor', 0, 250)
        self.assertEqual(run(cfg), run(cfg))

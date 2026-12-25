import random
import unittest

from adaptive import snapshot, retention
from dual_v3 import DualV3, hot_core, run
from experiment import START, train_game
from test_adaptive import examples


def set_error(layer, value, n=100):
    layer.errors.clear()
    layer.errors.extend([value]*n)
    layer.surprise = value


class V3Tests(unittest.TestCase):
    def test_toxic_fallback_and_minimum_window(self):
        m = DualV3(11, 80)
        m.long.learn(START, 4, 1)
        for value, n, expected in [(1, 49, [4]), (0.90, 50, [4]), (0.91, 50, list(range(9)))]:
            set_error(m.long, value, n)
            self.assertEqual(m.best(START), expected)
        m.touch(START, 4)
        self.assertEqual(m.counts['blocked'], 1)
        self.assertEqual(m.long.index[START, 4].heat, 1)
        m.fast.learn(START, 0, 1)
        self.assertEqual(m.best(START), [0, 2, 6, 8])
        set_error(m.fast, 1)
        self.assertEqual(m.best(START), list(range(9)))

    def test_blocked_archive_observes_and_recovers(self):
        m = DualV3(12, 100)
        m.long.learn(START, 0, 1)
        set_error(m.long, 2)
        self.assertTrue(m.toxic(m.long))
        for i in range(56):
            m.update_game([(START, 8)], 1)
            m.finish_game()
        self.assertEqual(m.long.error_count, 56)
        self.assertAlmostEqual(m.long.surprise, 0.88)
        self.assertFalse(m.toxic(m.long))
        self.assertEqual(m.long.index[START, 0].value, 1)

    def test_elastic_resize_both_directions(self):
        pairs = list(examples())
        for floor in (60, 80):
            m = DualV3(0, 60, floor)
            for i, pair in enumerate(pairs[:140]):
                key = m.key(*pair)
                m.long.learn(*key, 1)
                m.long.index[key].heat = i+1
            core = hot_core(m, snapshot(m))
            set_error(m.long, 1.5)
            for pair in pairs[140:200]:
                m.learn(*pair, 1)
            for i, pair in enumerate(pairs[200:300]):
                m.learn(*pair, 1)
                m.finish_game()
                m.check_budget()
                self.assertEqual(len(m.short) + len(m.long.index), 200)
                self.assertEqual(len(m.long.slots), max(floor, 139-i))
                if i < 140-floor:
                    self.assertNotIn(m.key(*pairs[i]), m.long.index)
            self.assertEqual(retention(m, core)['long_same_value_pct'], 100)
            self.assertEqual(len(m.long.index), floor)
            set_error(m.long, 0.1)
            set_error(m.fast, 0.4)
            for key in list(m.short):
                m.promote(key, 1)
                m.check_budget()
            self.assertEqual(len(m.fast.slots), 60)
            self.assertEqual(len(m.long.slots), 140)

    def test_spare_slot_first_and_rate_limit(self):
        m = DualV3(0, 60, 80)
        pairs = list(examples())
        for pair in pairs[:60]:
            m.learn(*pair, 1)
        m.long.learn(*m.key(*pairs[100]), 1)
        set_error(m.long, 1.0)
        set_error(m.fast, 0.92)
        m.expand_fast()
        self.assertEqual(len(m.fast.slots), 60)
        set_error(m.fast, 0.2)
        for pair in pairs[60:70]:
            m.learn(*pair, 1)
            m.check_budget()
        self.assertEqual(len(m.fast.slots), 61)
        self.assertEqual(len(m.long.index), 1)

    def test_dynamic_budget_after_every_training_game(self):
        m = DualV3(45, 60, 60)
        rng = random.Random(13)
        for i in range(1200):
            train_game(m, rng, 1 if i % 2 else -1, misere=400 <= i < 800)
            self.assertEqual(len(m.fast.slots) + len(m.long.slots), 200)
            self.assertLessEqual(len(m.short) + len(m.long.index), 200)
            for layer in (m.long, m.fast):
                self.assertEqual(sum(c is not None for c in layer.slots), len(layer.index))

    def test_reproducible(self):
        config = ('v3_elastic_core60', 3, 100)
        rows, trace, probes = run(config)
        self.assertEqual(run(config), (rows, trace, probes))
        self.assertEqual(len(probes), 3)
        for row in trace:
            self.assertEqual(row['moves'], sum(row[k+'_moves'] for k in
                             ('fast', 'archive', 'unknown', 'explore')))
            self.assertLessEqual(row['blocked_moves'], row['unknown_moves'])

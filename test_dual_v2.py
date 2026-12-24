import random
import unittest

from adaptation import rates
from adaptive import probe
from dual_v2 import DualV2, SPLITS, run
from experiment import START, train_game
from test_adaptive import examples


class ArbitrationTests(unittest.TestCase):
    def test_capacity_and_packed_storage(self):
        for size in SPLITS.values():
            mem = DualV2(0, size)
            for i, pair in enumerate(examples()):
                for _ in range(3 if i < 180 else 1):
                    mem.learn(*pair, 1)
                    self.assertLessEqual(len(mem.short), size)
                    self.assertLessEqual(len(mem.long.index), 200 - size)
                    self.assertLessEqual(len(mem.short) + len(mem.long.index), 200)
            self.assertEqual(len(mem.short) + len(mem.long.index), 200)
            for layer in (mem.fast, mem.long):
                for cell in layer.slots:
                    self.assertIs(cell, layer.index[cell.state, cell.action])

    def test_passive_feedback_both_directions(self):
        for fast_first in (True, False):
            mem = DualV2(0, 80)
            mem.fast.learn(START, 0, 1)
            mem.long.learn(START, 0, 0.5)
            mem.fast.surprise = 0 if fast_first else 1
            mem.long.surprise = 1 if fast_first else 0
            mem.touch(START, 8)
            self.assertEqual(mem.counts['fast' if fast_first else 'archive'], 1)
            mem.update_game([(START, 8)], -1)
            self.assertEqual(list(mem.fast.errors), [2])
            self.assertEqual(list(mem.long.errors), [1.5])
            self.assertAlmostEqual(mem.short[START, 0].value, 0.6)
            self.assertEqual(mem.long.index[START, 0].value, 0.5)

    def test_lock_thresholds_and_cold_start(self):
        for archive, fast, n, locked in [(1.9, 0.1, 49, False), (0.51, 0.6, 50, True),
                                         (0.45, 0.2, 50, True), (0.5, 0.5, 50, False)]:
            mem = DualV2(2, 100)
            for board, action in examples():
                key = mem.key(board, action)
                if key[0] != START:
                    mem.long.learn(*key, 1)
                if len(mem.long.index) == 100:
                    break
            mem.long.errors.extend([archive] * n)
            mem.long.surprise, mem.fast.surprise = archive, fast
            self.assertEqual(mem.locked, locked)
            for _ in range(3):
                mem.learn(START, 4, 1)
            self.assertEqual((START, 4) in mem.long.index, not locked)
            self.assertEqual((START, 4) in mem.short, locked)
            if locked:
                mem.long.surprise = 0
                mem.learn(START, 4, 1)
                self.assertEqual(mem.promotions, 1)

    def test_cold_fill_cannot_overwrite_locked_keys(self):
        mem = DualV2(0, 100)
        mem.long.learn(START, 4, -1)
        mem.long.errors.extend([1.4] * 50)
        mem.long.surprise = 1.4
        for _ in range(3):
            mem.learn(START, 4, 1)
            mem.learn(START, 0, 1)
        self.assertTrue(mem.locked)
        self.assertEqual(mem.long.index[START, 4].value, -1)
        self.assertEqual(mem.long.index[START, 0].value, 1)
        self.assertEqual(mem.promotions, 1)

    def test_fallback_and_arbitration(self):
        mem = DualV2(0, 100)
        self.assertEqual(mem.best(START), list(range(9)))
        mem.long.learn(START, 4, 1)
        self.assertEqual(mem.best(START), [4])
        mem.fast.learn(START, 0, 1)
        self.assertEqual(mem.best(START), [0, 2, 6, 8])
        mem.fast.surprise = 0.8
        self.assertEqual(mem.best(START), [4])
        mem.fast.learn('....X....', 0, 1)
        self.assertEqual(mem.best('....X....'), [0, 2, 6, 8])

    def test_probe_is_passive_and_counts_balance(self):
        mem = DualV2(4, 100)
        rng = random.Random(42)
        for i in range(400):
            train_game(mem, rng, 1 if i % 2 else -1)
        before = (mem.counts.copy(), list(mem.fast.errors), list(mem.long.errors))
        probe(mem, 'B', 0)
        self.assertEqual(before, (mem.counts, list(mem.fast.errors), list(mem.long.errors)))
        self.assertEqual(rates(mem, True), rates(mem, False)[::-1])
        stats = mem.interval()
        self.assertEqual(sum(v for k,v in stats.items() if k.endswith('_moves')), stats['moves'])
        self.assertEqual(stats['fast_window'], 100)
        self.assertLessEqual(stats['archive_window'], 100)

    def test_no_boundary_signal(self):
        for policy in SPLITS:
            rows, trace, probes = run((policy, 1, 500))
            self.assertEqual(len(probes), 3)
            for i in (2, 4):
                self.assertEqual(rows[i]['win_pct'], rows[i-1]['loss_pct'])
            for prev, cur in zip(trace, trace[1:]):
                if not cur['elapsed']:
                    for field in ('surprise_fast', 'surprise_archive'):
                        self.assertEqual(prev[field], cur[field])

import random
import unittest

from adaptation import rates, run
from experiment import Memory, train_game, evaluate, key_positions


class Adaptation(unittest.TestCase):
    def test_reward(self):
        for side in (1, -1):
            for seed in range(10):
                a, b = [Memory(20, 'heat', 1) for _ in range(2)]
                train_game(a, random.Random(seed), side)
                train_game(b, random.Random(seed), side, misere=True)
                self.assertEqual(a.index.keys(), b.index.keys())
                for key in a.index:
                    self.assertEqual(a.index[key].value, -b.index[key].value)

    def test_fast_evaluation(self):
        keys = key_positions()
        for sym in (False, True):
            mem = Memory(200, 'heat', 4)
            mem.symmetry = sym
            rng = random.Random(22)
            for i in range(500):
                train_game(mem, rng, 1 if i % 2 else -1, misere=True)
            before = repr(mem.slots)
            expected = tuple(evaluate(mem, keys)[:3])
            self.assertEqual(rates(mem, False), expected)
            self.assertEqual(rates(mem, True), expected[::-1])
            self.assertEqual(before, repr(mem.slots))

    def test_switches(self):
        rows = run(('fifo', True, 0, 500, 50))
        self.assertEqual(len(rows), 6)
        for i in (2, 4):
            self.assertEqual(rows[i-1][4], rows[i][4])
            self.assertEqual(rows[i-1][6:9], rows[i][6:9][::-1])
            self.assertEqual(rows[i][-3:], (0, 0, 50))
            self.assertEqual(rows[i+1][-2:], (50, 0))
        short = run(('fifo', False, 0, 1, 200))
        self.assertLess(short[2][-1], 6)

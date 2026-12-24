import unittest
from experiment import Memory, START, evaluate, key_positions, play, result, train_game
import random


class Tests(unittest.TestCase):
    def test_board(self):
        self.assertEqual(play(START, 0), 'X........')
        self.assertEqual(result('XOO.X...X'), 1)
        self.assertEqual(result('XXXOO....'), 1)
        self.assertEqual(result('OOOXX.X..'), -1)
        self.assertEqual(result('XOXXOOOXX'), 0)

    def test_solver_and_baseline(self):
        keys = key_positions()
        self.assertEqual(len(keys), 1616)
        self.assertEqual(keys['XX..O....'], 2)
        self.assertEqual(evaluate(Memory(0, 'fifo', 0), keys)[:3],
                         [43.65079, 12.69841, 43.65079])

    def test_fifo(self):
        m = Memory(2, 'fifo', 1)
        for a in (0, 1, 0, 2):
            m.learn(START, a, 1)
        self.assertEqual(m.best(START), [1, 2])

    def test_heat(self):
        m = Memory(2, 'heat', 1)
        m.learn(START, 0, 1)
        m.slots[0].heat = 1
        m.learn(START, 1, 1)
        m.learn(START, 2, -1)
        self.assertEqual(m.best(START), [0])
        self.assertNotIn((START, 1), m.index)

    def test_bounds_and_frozen_evaluation(self):
        for policy in ('random', 'fifo', 'heat'):
            m = Memory(10, policy, 1)
            rng = random.Random(2)
            for i in range(100):
                train_game(m, rng, 1 if i % 2 else -1)
                self.assertLessEqual(len(m.index), 10)
            for c in m.slots:
                self.assertIs(m.index[c.state, c.action], c)
            before = repr(m.slots)
            evaluate(m, key_positions())
            self.assertEqual(before, repr(m.slots))

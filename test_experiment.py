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


class Variants(unittest.TestCase):
    def test_equivalent_actions(self):
        m = Memory(5, 'combined', 1)
        m.learn(START, 0, 1)
        m.learn(START, 8, 1)
        self.assertEqual(len(m.index), 1)
        self.assertEqual(m.best(START), [0, 2, 6, 8])
        m.learn('XX..O....', 2, 1)
        self.assertEqual(m.best('..X.OX...'), [8])

    def test_symmetry_space(self):
        from experiment import D4, moves, canonical
        m = Memory(1, 'symmetry', 0)
        visited, pairs = set(), set()

        def visit(board):
            if board in visited:
                return
            visited.add(board)
            if result(board) is None:
                for a in moves(board):
                    pairs.add((board, a))
                    visit(play(board, a))

        visit(START)
        self.assertEqual(len({canonical(b)[0] for b in visited}), 765)
        self.assertEqual(len(pairs), 16167)
        unique = {m.key(*pair) for pair in pairs}
        self.assertEqual(len(unique), 2096)
        for board, action in unique:
            for perm in D4:
                other = ''.join(board[i] for i in perm)
                self.assertEqual(m.key(other, perm.index(action)), (board, action))

    def test_decay_and_negative(self):
        m = Memory(5, 'combined', 1)
        m.learn(START, 0, -1)
        m.touch(START, 4)
        self.assertEqual(m.slots[0].heat, 2)
        for _ in range(100):
            m.finish_game()
        self.assertAlmostEqual(m.slots[0].heat, 1.9)
        before = repr(m.slots)
        evaluate(m, key_positions())
        self.assertEqual(before, repr(m.slots))

    def test_one_cold_slot(self):
        m = Memory(3, 'heat', 1)
        for a in range(3):
            m.learn(START, a, 1)
        m.touch(START, 0)
        m.touch(START, 1)
        for a in range(3, 9):
            m.learn(START, a, -1)
        self.assertEqual(m.replaced, {2})

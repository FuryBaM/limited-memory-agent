import unittest
from math import isclose

from adaptive import POLICIES, Dual, Surprise, create, retention, run, snapshot
from experiment import START, canonical, moves, play, result


def examples():
    seen = set()
    pending = [START]
    while pending:
        board = pending.pop()
        state, mapping = canonical(board)
        if state in seen or result(board) is not None:
            continue
        seen.add(state)
        yield board, moves(board)[0]
        pending.extend(play(board, a) for a in moves(board))


class Adaptive(unittest.TestCase):
    def test_symmetry(self):
        for name in POLICIES:
            mem = create(name, 3)
            mem.learn(START, 0, 1)
            self.assertEqual(mem.best(START), [0, 2, 6, 8])

    def test_known_only_and_before_update(self):
        m = Surprise(1, True)
        self.assertAlmostEqual(m.explore, 0.05)
        m.update_game([(START, 0)], 1)
        self.assertEqual(m.error_count, 0)
        m.update_game([(START, 8)], -1)
        self.assertEqual(m.error_count, 1)
        self.assertEqual(m.surprise, 2)
        self.assertAlmostEqual(m.explore, 0.35)
        self.assertAlmostEqual(m.index[START, 0].value, 0.6)
        for _ in range(100):
            m.finish_game()
        self.assertAlmostEqual(m.index[START, 0].heat, 0.85)
        for _ in range(100):
            m.update_game([(START, 4)], 1)
        self.assertEqual(len(m.errors), 100)
        self.assertAlmostEqual(m.surprise, 0.02)
        m.update_game([(START, 4)], 1)
        self.assertEqual(m.surprise, 0)
        self.assertEqual(Surprise(1, False).explore, 0.1)

    def test_priority_and_transfer(self):
        m = Dual(0)
        for _ in range(3):
            m.learn(START, 0, 1)
        self.assertFalse(m.short)
        self.assertEqual(m.best(START), [0, 2, 6, 8])
        m.learn(START, 4, 1)
        self.assertEqual(m.best(START), [4])
        m.learn(START, 4, 1)
        self.assertEqual(m.short[START, 4].confirmations, 1)
        m.learn(START, 4, -1)
        self.assertEqual(m.short[START, 4].confirmations, 0)
        self.assertEqual(m.promotions, 1)

    def test_full_capacity_and_fifo(self):
        m = Dual(10)
        pairs = list(examples())
        for i, pair in enumerate(pairs):
            for _ in range(3 if i < 180 else 1):
                m.learn(*pair, 1)
                self.assertLessEqual(len(m.short), 50)
                self.assertLessEqual(len(m.long.index), 150)
                self.assertLessEqual(len(m.short) + len(m.long.index), 200)
        self.assertEqual(len(m.long.index), 150)
        self.assertEqual(list(m.short), [m.key(*p) for p in pairs[-50:]])

    def test_survival_by_identity_and_value(self):
        m = Dual(0)
        for _ in range(3):
            m.learn(START, 4, 1)
        m.learn(START, 0, 1)
        cohort = snapshot(m)
        m.learn(START, 0, -1)
        stats = retention(m, cohort)
        self.assertEqual(stats['all_survival_pct'], 100)
        self.assertEqual(stats['all_same_value_pct'], 50)
        del m.short[START, 0]
        m.learn(START, 0, 1)
        self.assertEqual(retention(m, cohort)['all_survival_pct'], 50)

    def test_control_and_repeatability(self):
        control = run(('oracle_reset', 3, 100))
        baseline = run(('decay', 3, 100))
        self.assertEqual(control[1]['win_pct'], baseline[1]['win_pct'])
        for i in (2, 4):
            self.assertEqual(control[i]['used'], 0)
            self.assertTrue(isclose(control[i]['win_pct'], 43.65079))
            self.assertEqual(control[i]['all_survival_pct'], 0)
        for p in POLICIES:
            self.assertEqual(run((p, 2, 20)), run((p, 2, 20)))

    def test_frozen_probe(self):
        from adaptive import probe
        from adaptation import rates
        mem = Dual(4)
        for _ in range(3):
            mem.learn(START, 4, 1)
        mem.learn(START, 0, 1)
        before = repr(snapshot(mem))
        both, short, long = probe(mem, 'B', 4)
        self.assertEqual(both['normal_win_pct'], rates(mem, False)[0])
        self.assertEqual(both['misere_win_pct'], rates(mem, True)[0])
        self.assertNotEqual(short['normal_win_pct'], long['normal_win_pct'])
        self.assertEqual(before, repr(snapshot(mem)))

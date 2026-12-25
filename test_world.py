import copy
import unittest

from world_graph import Agent, Graph
from world_v5 import World, TEST, evaluate, run


class GraphTests(unittest.TestCase):
    def test_unseen_objects(self):
        w = World('temperature', 0)
        for _ in range(1000):
            self.assertNotIn(w.encounter(False)[0], TEST)
        self.assertEqual(len(set(TEST)), 32)

    def test_no_feedback_for_pass_and_bounded_storage(self):
        a = Agent(0)
        a.feedback(TEST[0], 'pass', 0)
        self.assertEqual(a.used, 0)
        for i in range(200):
            a.feedback((i, i+1, i+2, i+3, i+4, i+5), 'touch', 1)
            self.assertLessEqual(a.used, 200)
        self.assertEqual(a.used, 200)
        self.assertTrue(all(g.evictions > 0 for g in a.layers))

    def test_discount_and_smoothing(self):
        g = Graph('test', 2, 0.5)
        for value in (1, 0):
            g.learn((0,), [(0,)], value)
        self.assertAlmostEqual(g.predict((0,)).probability, 1.5/3.5)
        self.assertAlmostEqual(g.predict((0,)).support, 1.5)
        self.assertEqual(g.predict((1,)).probability, 0.5)

    def test_hidden_relation_not_fixed_sensor(self):
        for index in range(5):
            a = Agent(42)
            for _ in range(4):
                for x in TEST:
                    a.feedback(x[:-1]+(0,), 'touch', 1 if x[index] else -1)
            self.assertEqual(a.fast.select(), (index,))
            for x in TEST:
                self.assertEqual(a.predict(x).action=='touch', bool(x[index]))

    def test_three_way_limit_and_noise(self):
        a = Agent(2)
        for x in TEST:
            a.feedback(x, 'touch', 1 if x[0] else -1)
        for rule in ('triple', 'noise'):
            self.assertEqual(evaluate(a, World(rule,0), False)['accuracy'], 50)

    def test_passive_archive_feedback_and_switch(self):
        a = Agent(5)
        for _ in range(60):
            a.feedback(TEST[0],'touch',1)
        for _ in range(30):
            a.feedback(TEST[0],'touch',-1)
        self.assertTrue(a.locked)
        self.assertGreater(a.archive.surprise, a.fast.surprise)
        self.assertEqual(a.predict(TEST[0]).action,'pass')
        for _ in range(40):
            a.feedback(TEST[0],'touch',1)
        self.assertFalse(a.locked)
        self.assertEqual(a.predict(TEST[0]).action,'touch')

    def test_evaluation_learns_nothing(self):
        a = Agent(33)
        w = World('temperature', 1)
        for _ in range(100):
            x,r = w.encounter(False)
            a.feedback(x,'touch',r)
        a.predict(TEST[0])
        original = copy.deepcopy([vars(g) for g in a.layers])
        rng = a.rng.getstate()
        normal = evaluate(a, w, False)
        other = evaluate(a, w, True)
        self.assertEqual(normal['accuracy']+other['accuracy'],100)
        self.assertEqual(a.rng.getstate(),rng)
        self.assertEqual(original,[vars(g) for g in a.layers])

    def test_replay_and_interaction(self):
        data = run(('interaction',0,200))
        self.assertEqual(data,run(('interaction',0,200)))
        last = {r['mode']: r['accuracy'] for r in data[0] if r['elapsed']==200 and r['phase']=='A1'}
        self.assertEqual(last['exact'],50)
        self.assertEqual(last['single'],50)
        self.assertEqual(last['dual'],100)

    def test_message_is_a_projection_of_prior_decisions(self):
        from world_report import message
        _, snapshots = run(('temperature', 0, 200))
        snap = next(s for s in snapshots if s['phase']=='A1' and s['elapsed']==200)
        before = copy.deepcopy(snap)
        p = message(snap['predictions'][16], snap['predictions'])
        self.assertEqual(p['action'], 'pass')
        self.assertEqual(p['evidence'], {'temperature':'hot'})
        self.assertEqual(p['contrast'], [{'field':'temperature','value':'cold','action':'touch'}])
        self.assertEqual(snap, before)

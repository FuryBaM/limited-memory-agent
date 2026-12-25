import copy
import unittest
from itertools import product

from concept_graph import ConceptAgent, induce
from world_v5 import TEST, evaluate
from world_v6 import Sandbox, run


class ConceptTests(unittest.TestCase):
    def test_reuse_at_different_depths(self):
        for width in (3,4,5,6):
            data = [(x,sum(x)%2) for x in product(range(2),repeat=width)]
            program = induce(data)
            self.assertIsNone(induce(data,max_depth=1))
            self.assertGreaterEqual(program.depth,2)
            self.assertEqual(len(program.nodes),width-1)
            for i,node in enumerate(program.nodes):
                self.assertLess(max(node.left,node.right),width+i)
            self.assertEqual(len({(program.encode(x),y) for x,y in data}),2)

    def test_discovers_different_partitions(self):
        data = [(x,int((x[0] and x[1]) != x[2])) for x in product(range(2),repeat=3)]
        program = induce(data)
        groups = {}
        for x,y in data:
            code = program.encode(x)
            self.assertEqual(groups.setdefault(code,y), y)
        self.assertEqual(len(groups),2)
        self.assertNotEqual(program.nodes[0].table, program.nodes[1].table)
        self.assertIsNone(program.encode((99,0,0)))

    def test_unseen_feature_positions_and_distractor(self):
        for active in [(1,3,4),(0,2,4),(1,2,3,4)]:
            a = ConceptAgent(12)
            for _ in range(3):
                for x in TEST:
                    reward = 1 if sum(x[i] for i in active)%2 else -1
                    a.feedback(x[:-1]+(0,), 'touch', reward)
            self.assertEqual(a.program.inputs,active)
            for x in TEST:
                self.assertEqual(a.predict(x).action=='touch',bool(sum(x[i] for i in active)%2))

    def test_rejection_and_bound(self):
        self.assertIsNone(induce([((0,1),1)]*20))
        self.assertIsNone(induce([(x,sum(x)%2) for x in product(range(2),repeat=4)],capacity=5))
        a = ConceptAgent(0)
        for i in range(1000):
            a.feedback((i,i+1,i+2), 'touch', 1 if i%2 else -1)
            self.assertLessEqual(a.used,200)
        self.assertLessEqual(len(a.history),96)
        self.assertIsNone(a.program)

    def test_blind_check(self):
        a = ConceptAgent(5)
        for i in range(48):
            reward = 1 if i%2 else -1
            a.feedback((i%2,), 'touch', reward if i<36 else -reward)
        self.assertIsNone(a.program)

    def test_frozen_transfer_and_inversion(self):
        a = ConceptAgent(0)
        w = Sandbox('triple',0)
        for _ in range(200):
            x,y = w.encounter(False)
            a.feedback(x,'touch',y)
        before = copy.deepcopy(vars(a))
        self.assertEqual(evaluate(a,w,False)['accuracy'],100)
        self.assertEqual(evaluate(a,w,True)['accuracy'],0)
        a.feedback(TEST[0],'pass',0)
        self.assertEqual(a.rng.getstate(),before.pop('rng').getstate())
        self.assertEqual(before,{k:v for k,v in vars(a).items() if k!='rng'})
        original = a.program
        for _ in range(60):
            x,y = w.encounter(True)
            a.feedback(x,'touch',y)
        self.assertIs(original,a.program)
        self.assertEqual(evaluate(a,w,True)['accuracy'],100)

    def test_replay(self):
        self.assertEqual(run(('four',0,100,True)),run(('four',0,100,True)))

    def test_frozen_transfer(self):
        from transfer_v6 import transfer
        rows = [r for r in transfer(0) if r['elapsed'] == 1000]
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r['peak'] <= 200 for r in rows))
        scores = {(r['pair'], r['mode']): r['accuracy'] for r in rows}
        self.assertEqual(scores['temperature+shape', 'one_level'], 50)
        self.assertEqual(scores['temperature+shape', 'reuse'], 100)
        self.assertEqual(scores['shape+surface', 'reuse'], 50)

import json
from copy import deepcopy
from unittest import TestCase

from build_v91_notebook import ROOT, notebook
from diagnose_v91 import start, load, evaluate
from mara.curiosity91 import Learner, K


class Curiosity91(TestCase):
    def test_prediction_before_update(self):
        a = Learner("ABCD",42)
        first = a.observe(1,3)
        self.assertAlmostEqual(first["error"],1-1/K)
        self.assertAlmostEqual(first["burn"],1-a.energy)
        second = a.observe(1,3)
        self.assertLess(second["error"],first["error"])
        self.assertAlmostEqual(sum(a.memory[1]),1.)

    def test_no_contact_bonus(self):
        a = Learner("ABCD",42)
        sid,t = a.initiate()
        old = a.weights.copy()
        e = a.receive(sid,t,1,3)
        self.assertEqual(e["pulse"],0.)
        self.assertEqual(old,a.weights)
        self.assertIsNone(a.history["A"].slow_error if sid!="A" else a.history["B"].slow_error)

    def test_receipts(self):
        a = Learner("ABCD",42)
        sid,t = a.initiate()
        old = deepcopy(a.memory)
        for args in (("foreign",t,1,2),(sid,t,1,8),(sid,t,-1,2),(sid,t+1,1,2)):
            with self.assertRaises(ValueError):
                a.receive(*args)
            self.assertEqual(old,a.memory)
        a.receive(sid,t,1,2)
        with self.assertRaises(ValueError):
            a.receive(sid,t,1,2)

    def test_frozen_choices_still_learn_facts(self):
        a = Learner("ABCD",42,False)
        for _ in range(40):
            a.advance(10)
            sid,t = a.initiate()
            if sid:
                a.receive(sid,t,1,3)
        self.assertEqual(set(a.weights.values()),{(.5,.5)})
        self.assertGreater(a.memory[1][3],1/K)

    def test_no_write_at_zero_energy(self):
        a = Learner("ABCD",42)
        a.energy = 0.
        self.assertEqual(a.observe(0,0)["dw"],0.)
        self.assertEqual(a.initiate(),(None,None))

    def test_paired_copies(self):
        a,w = start(42)
        original = deepcopy(a.memory)
        x = load(a,w,42,True)
        self.assertEqual(original,a.memory)
        self.assertEqual(x,load(a,w,42,True))
        self.assertEqual(x["end"]["known_error"],x["rest"]["known_error"])
        self.assertTrue(0<=x["end"]["coherence"]<=1.)
        self.assertEqual(sum(x["immediate"].values()),40)
        self.assertEqual(load(a,w,42,True,True)["end"]["burn"],0.)

    def test_matched(self):
        _,world = start(0,"matched")
        domains = {}
        for sid,role in world.roles.items():
            domains[role] = {world.next(sid)[0] for _ in range(500)}
        self.assertEqual(domains["noise"],domains["stable"] | domains["gradual"])
        self.assertEqual(len(domains["stable"]),len(domains["gradual"]))

    def test_counts(self):
        r = evaluate([0,1],40)
        json.dumps(r,allow_nan=False)
        for m,d in r["summary"].items():
            self.assertEqual(sum(sum(b.values()) for b in d["bands"].values()),80)
            self.assertEqual(len(d["noise"]["curve"]),40)

    def test_notebook(self):
        path = ROOT/"kaggle_v91.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

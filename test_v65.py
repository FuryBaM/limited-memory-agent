import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v65_notebook import ROOT, notebook
from diagnose_v64 import fresh as previous
from diagnose_v65 import fresh, series
from mara.dialogue65 import Core65, PRICE, utility
from mara.tensor_backend import LIB


def observe(c,s,a,n,g=0.,h=0.):
    c.choose(s,[a])
    return c.settle(n,g,h)


def changed():
    c = fresh(policy="plan")
    for _ in range(10):
        observe(c,0,0,1)
        observe(c,1,0,2)
        observe(c,2,0,None,1.)
        observe(c,0,1,3)
        observe(c,3,0,4)
        observe(c,4,0,None,.25)
    for _ in range(4):
        observe(c,2,0,None,0.,1.)
    return c


@skipUnless(LIB.is_file(),"build libmara first")
class ForecastTests(TestCase):
    def test_revalue_without_revisiting_root(self):
        for policy,expected in (("reactive",0),("one",0),("plan",1)):
            c = changed()
            c.policy = policy
            before = deepcopy(c.experience)
            energy = c.energy
            d = c.choose(0,[0,1])
            self.assertEqual(max(d.values,key=lambda item:utility(item[1]))[0],expected)
            self.assertEqual(c.experience,before)
            self.assertAlmostEqual(energy-c.energy,d.cost)
            self.assertEqual(d.cost,PRICE*d.work)
            self.assertEqual(sum(d.prediction[0]),1.)

    def test_energy_limits_and_partial_pass(self):
        for energy,work,depth in [(0.,0,0),(PRICE,1,0),(PRICE*3,3,1)]:
            c = changed()
            c.field.energy = energy
            d = c.choose(0,[0,1])
            self.assertEqual((d.work,d.depth),(work,depth))
            self.assertLessEqual(d.cost,energy)
            self.assertGreaterEqual(c.energy,0.)
        c = fresh(price=0.)
        observe(c,0,0,0)
        self.assertEqual(c.choose(0,[0,1]).cost,0.)

    def test_contract(self):
        c = fresh()
        with self.assertRaises(RuntimeError):
            c.settle(None,1.,0.)
        for args in ((8,[0]),(1,[]),(1,[True]),(1,[1,1])):
            with self.assertRaises(ValueError):
                c.choose(*args)
        self.assertIsNone(c.choose(0,[0]).prediction)
        with self.assertRaises(RuntimeError):
            c.choose(0,[0])
        with self.assertRaises(ValueError):
            c.settle(None,1.1,0.)
        c.settle(None,.7,.6)
        self.assertEqual(c.choose(0,[0]).prediction[1:],(.7,.6))
        self.assertEqual(c.settle(None,.7,.6),0.)
        with self.assertRaises(RuntimeError):
            c.settle(None,1.,0.)

    def test_frozen(self):
        c = fresh(frozen=True)
        observe(c,0,0,1,1.)
        self.assertFalse(c.experience)

    def test_eviction(self):
        c = fresh(limit=34)
        for i in range(64):
            observe(c,i//8,i%8,i%8)
            self.assertLessEqual(c.memory.peak,34)
        self.assertIn((7,7),c.experience)
        self.assertLess(len(c.experience),64)

    def test_resume(self):
        with TemporaryDirectory() as d:
            for ext in ("json","safetensors"):
                c = changed()
                c.choose(0,[0,1])
                p = Path(d)/("state."+ext)
                c.save(p)
                other = Core65.load(p,backend="py")
                self.assertEqual(other.experience,c.experience)
                self.assertEqual(other.decisions,c.decisions)
                with self.assertRaises(RuntimeError):
                    other.settle(None,0.,1.)
                self.assertEqual(other.choose(0,[0,1]).depth,3)

    def test_bad_distribution(self):
        data = changed().dump_internal()
        data["records"][0][2]["probabilities"] = [0.]*9
        with self.assertRaises(ValueError):
            fresh().restore_internal(data)

    def test_migration(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"old.json"
            c = previous()
            c.hear("река")
            c.save(p)
            other = Core65.load(p,backend="py")
            self.assertFalse(other.experience)
            self.assertEqual(other.banks["A"].links.state(),c.banks["A"].links.state())

    def test_replay(self):
        args = ("adaptive",31,12,.3,.18)
        self.assertEqual(series(*args),series(*args))


class NotebookTests(TestCase):
    def test_notebook(self):
        p = ROOT/"kaggle_v65.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(p),"exec")

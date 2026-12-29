import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v66_notebook import ROOT, notebook
from diagnose_v66 import fresh, series
from diagnose_v65 import fresh as previous
from mara.dialogue66 import Core66, DEPTH, GAMMA
from mara.tensor_backend import LIB


def trained(**kw):
    c = fresh(**kw)
    for a in [0,1]:
        c.choose(0,[a])
        c.settle(1,0.,0.)
    return c


@skipUnless(LIB.is_file(),"build libmara first")
class RegulationTests(TestCase):
    def test_delayed_credit(self):
        c = trained()
        d = c.choose(0,[0,1])
        c.settle(1,.2,.1)
        self.assertEqual(sum(r.visits for r in c.estimates),0)
        c.choose(1,[1])
        c.settle(None,.6,.3)
        r = c.estimates[d.depth]
        self.assertEqual(r.visits,1)
        self.assertAlmostEqual(r.benefit,.2+GAMMA*.6)
        self.assertAlmostEqual(r.harm,.1+GAMMA*.3)
        self.assertEqual(r.work,d.work)
        self.assertIsNone(c.trace)
        with self.assertRaises(RuntimeError):
            c.settle(None,1.,0.)

    def test_new_choice_closes_trace(self):
        c = trained()
        d = c.choose(0,[0,1])
        c.settle(0,.8,0.)
        c.choose(0,[1,0])
        self.assertEqual(c.estimates[d.depth].benefit,.8)
        c.settle(None,0.,1.)
        self.assertEqual(sum(r.visits for r in c.estimates),2)

    def test_distribution(self):
        c = fresh()
        before = c.distribution(3,.5)
        for _ in range(10):
            c.estimates[4].update(1.,0.,30,1.)
        after = c.distribution(3,.5)
        self.assertGreater(after[4],before[4])
        c.price = .1
        self.assertGreater(c.distribution(3,.5)[0],after[0])
        c.field.energy = 0.
        p = c.distribution(3,1.)
        self.assertAlmostEqual(sum(p),1.)
        self.assertEqual(len(p),DEPTH+1)

    def test_frozen_and_ablation(self):
        for c in (trained(learn_depth=False),trained()):
            if c.learn_depth:
                c.field.frozen = True
            c.choose(0,[0,1])
            c.settle(None,1.,0.)
            self.assertFalse(any(r.visits for r in c.estimates))
            self.assertGreater(c.chemistry.noradrenaline,0.)

    def test_resume(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                p = Path(td)/("state."+ext)
                c = trained()
                for _ in range(8):
                    c.choose(0,[0,1])
                    c.settle(None,1.,0.)
                c.save(p)
                other = Core66.load(p,backend="py")
                self.assertEqual(c.estimates,other.estimates)
                self.assertEqual(c.memory.used,other.memory.used)
                self.assertEqual(c.choose(0,[0,1]),other.choose(0,[0,1]))
                c.save(p)
                with self.assertRaises(RuntimeError):
                    Core66.load(p,backend="py").settle(None,1.,0.)

    def test_legacy(self):
        c = previous()
        c.choose(2,[2])
        c.settle(None,1.,0.)
        with TemporaryDirectory() as td:
            p = Path(td)/"legacy.json"
            c.save(p)
            m = Core66.load(p,backend="py")
            self.assertEqual(c.experience,m.experience)
            self.assertFalse(any(r.visits for r in m.estimates))

    def test_corrupted(self):
        data = trained().dump_internal()
        data["estimates"][2]["work"] = float("nan")
        with self.assertRaises(ValueError):
            fresh().restore_internal(data)

    def test_limit(self):
        c = fresh(limit=50)
        for i in range(64):
            c.choose(i//8,[i%8])
            c.settle(i%8,0.,0.)
        self.assertLessEqual(c.memory.peak,50)
        self.assertLess(len(c.experience),64)

    def test_reproducible(self):
        args = ("learned",1,.3,.18,.0006)
        self.assertEqual(series(*args),series(*args))


class NotebookTests(TestCase):
    def test_generated(self):
        p = ROOT/"kaggle_v66.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v73_notebook import ROOT, notebook
from diagnose_v73 import fresh, stimuli, trial
from mara.dialogue72 import Core72
from mara.dialogue73 import Core73, Regulation
from mara.tensor_backend import LIB


class ControllerTests(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v73.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_pair(self):
        a,b = Regulation(),Regulation()
        first = a.controls(0)
        a.credit(0,.9,True)
        self.assertEqual(a.weights,[0]*4)
        for x,y in zip(first,a.controls(0)):
            self.assertAlmostEqual(x+y,1)
        a.credit(0,-.4,True)
        b.credit(0,-.4,True)
        b.credit(0,.9,True)
        self.assertEqual(a.weights,[-w for w in b.weights])
        self.assertTrue(all(x*y>0 for x,y in zip(a.weights,[v-.5 for v in first])))

    def test_bounds(self):
        for mode in ("fixed","explore","adaptive"):
            r = Regulation(mode)
            for i in range(500):
                r.credit(2,(-2.,1.)[i%2],True)
                r.validate()
                self.assertTrue(all(0<x<1 for x in r.controls(2)))
            if mode!="adaptive":
                self.assertEqual(r.weights,[0.]*4)


@skipUnless(LIB.is_file(),"build libmara first")
class IntegrationTests(TestCase):
    def test_probe(self):
        c = fresh()
        c.hear("старт")
        b = c.bank("A")
        x = stimuli(2)[0][0]
        old = c.dump_internal()
        b.respond(x,isolated=True)
        self.assertEqual(old,c.dump_internal())
        self.assertIs(b.regulator,c.regulator)

    def test_feedback(self):
        c = fresh()
        a,b = [c.signal(i,0,1,.5) for i in range(2)]
        with self.assertRaises(ValueError):
            c.resolve(a,1.,0.)
        c.advance(.2)
        c.resolve(a,1.,0.)
        self.assertEqual(c.regulator.count,1)
        with self.assertRaises(ValueError):
            c.resolve(a,1.,0.)
        c.release(b)
        key = c.signal(0,0,1,.5)
        self.assertEqual(c.regulator.count,0)
        c.advance(.1)
        c.resolve(key,0.,1.)
        self.assertEqual(c.regulator.rounds,1)
        self.assertLess(c.regulator.previous,-1.)

    def test_frozen(self):
        c = fresh(frozen=True)
        k = c.signal(0,0,1,.4)
        c.advance(.1)
        c.resolve(k,1.,0.)
        self.assertEqual(c.regulator.rounds,0)

    def test_resume_and_migrate(self):
        with TemporaryDirectory() as folder:
            c = fresh()
            c.hear("старт")
            a,b = [c.signal(i,0,2,.5) for i in range(2)]
            c.advance(.4)
            c.resolve(a,1.,0.)
            for ext in ("json","safetensors"):
                p = Path(folder)/("state."+ext)
                c.save(p)
                restored = Core73.load(p,backend="py")
                self.assertEqual(c.regulator,restored.regulator)
                self.assertIs(restored.bank("A").regulator,restored.regulator)
                restored.resolve(b,0.,1.)
                self.assertEqual(restored.regulator.rounds,1)
            c.resolve(b,0.,1.)
            for obj in (c,restored):
                obj.bank("A").respond(stimuli(0)[0][0],True)
            self.assertEqual(c.bank("A").state(),restored.bank("A").state())
            old = Core72(backend="py")
            old.hear("старт")
            old.save(p)
            self.assertEqual(Core73.load(p,backend="py").bank("A").state(),old.bank("A").state())

    def test_validation(self):
        c = fresh()
        d = c.dump_internal()
        d["policy"]["weights"][0] = float("nan")
        with self.assertRaises(ValueError):
            fresh().restore_internal(d)

    def test_paired(self):
        a = trial(0,"adaptive")
        b = trial(0,"adaptive")
        self.assertEqual(a["trace"],b["trace"])
        self.assertLessEqual(a["peak"],200)
        self.assertEqual(a["before"],trial(0,"fixed")["before"])
        self.assertEqual(a["trace"][:2],trial(0,"explore")["trace"][:2])

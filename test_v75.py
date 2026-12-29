import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v75_notebook import ROOT, notebook
from diagnose_v75 import fresh, world, fork, run, experiment, STEPS
from mara.dialogue75 import Core75
from mara.tensor_backend import LIB


class Notebook(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v75.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")


@skipUnless(LIB.is_file(),"build libmara first")
class Loop(TestCase):
    def setUp(self):
        self.c = fresh(mode="off",initiation=0.)
        self.c.hear("старт")
        self.x = world(0)[0][0]

    def test_preview(self):
        c = self.c
        before = c.dump_internal()
        self.assertIn(c.prefer({1:self.x,3:self.x}),(1,3))
        self.assertEqual(c.dump_internal(),before)
        with self.assertRaises(ValueError):
            c.prefer({})

    def test_credit_actual_source(self):
        c = self.c
        menu = {1:self.x,2:self.x}
        rejected = c.prefer(menu)
        actual = 3-rejected
        c.experience_source(actual,self.x,1.,0.)
        self.assertEqual(c.sources[rejected].good,.5)
        self.assertGreater(c.sources[actual].good,.5)
        self.assertLess(c.sources[actual].bad,.5)
        self.assertEqual(c.prefer(menu),actual)
        self.assertFalse(c.jobs)
        self.assertEqual(c.regulator.rounds,1)

    def test_invalid_delivery(self):
        c = self.c
        before = c.dump_internal()
        for args in ((8,self.x,1.,0.),(0,self.x,1.,-1.),(0,[0.]*32,1.,0.)):
            with self.assertRaises(ValueError):
                c.experience_source(*args)
        self.assertEqual(before,c.dump_internal())
        c.memory.speakers["A"].locked = True
        with self.assertRaises(ValueError):
            c.experience_source(1,self.x,1.,0.)

    def test_busy(self):
        c = self.c
        key = c.signal(1,0,2,.7)
        with self.assertRaises(RuntimeError):
            c.experience_source(0,self.x,1.,0.)
        self.assertEqual(c.jobs[key].progress,0)

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                path = Path(td)/("state."+ext)
                c = self.c
                c.experience_source(2,self.x,.7,.1)
                c.save(path)
                other = Core75.load(path,backend="py")
                self.assertEqual(c.sources,other.sources)
                self.assertEqual(c.regulator,other.regulator)
                self.assertEqual(c.prefer({1:self.x,2:self.x}),other.prefer({1:self.x,2:self.x}))

    def test_no_fresh_noise(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"fork.json"
            data = world(0)
            fork(path,0,data[0],1,False)
            c = Core75.load(path,backend="py")
            self.assertEqual(c.rank.mode,"off")
            self.assertFalse(c.bank("A").stochastic)
            a = run(path,data)
            self.assertEqual(a,run(path,data,a["seen"]))
            self.assertEqual(a["proposals"],a["seen"])
            self.assertEqual(len(a["seen"]),STEPS)

    def test_yoked(self):
        groups = experiment(0,3,False)["groups"]
        self.assertEqual(groups["active"]["match"],1)
        self.assertEqual(groups["common"]["exposure"],0)
        for k in ("exposure","value","entropy"):
            self.assertEqual(groups["active"][k],groups["yoked"][k])
        for arm in groups.values():
            self.assertEqual(arm["preference"][0],groups["active"]["preference"][0])
            self.assertLessEqual(arm["peak"],200)

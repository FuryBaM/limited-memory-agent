import ctypes as C
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v63_notebook import ROOT, notebook
from diagnose_v62 import fresh as old
from diagnose_v63 import fresh, teach, rhythm, reversal
from mara.dialogue60 import SLOTS
from mara.dialogue62 import Chunks62
from mara.dialogue63 import Chunks63, Core63, Evidence, Q
from mara.tensor_backend import LIB


@skipUnless(LIB.is_file(),"build libmara first")
class StabilityTests(TestCase):
    def trained(self):
        b = Chunks63(42)
        for _ in range(12):
            teach(b,0,1)
            teach(b,1,2)
        return b

    def test_one_shot_matches_v62(self):
        a,b = Chunks62(42),Chunks63(42)
        for m in (a,b):
            teach(m,0,1)
        self.assertEqual(sum(b.evidence.stable)+sum(b.evidence.pending),0)
        a.decay(12000)
        b.decay(12000,rhythm(12000))
        self.assertEqual(a.links.state(),b.links.state())
        self.assertEqual(b.strengths(),[])

    def test_no_free_evidence(self):
        b = self.trained()
        b.reset()
        b.links.activity[0] = 1.
        before = b.links.matrix()
        state = b.evidence.state()
        depths = (C.c_float*1000)(*([1.]*1000))
        b.decay(1000,depths)
        self.assertGreater(b.evidence.stable[1],state["stable"][1])
        for i,row in enumerate(before):
            for j,w in enumerate(row):
                k = i*8+j
                self.assertLessEqual(abs(b.links.matrix()[i][j]),abs(w))
                self.assertLessEqual(b.evidence.stable[k]+b.evidence.pending[k],
                                     state["stable"][k]+state["pending"][k])

    def test_sleep_vs_ablated(self):
        a,b = self.trained(),self.trained()
        a.decay(12000)
        b.decay(12000,rhythm(12000))
        self.assertEqual(a.links.rng,b.links.rng)
        self.assertGreater(b.links.matrix()[0][1],a.links.matrix()[0][1])
        self.assertGreater(b.evidence.stable[1],a.evidence.stable[1])

    def test_intrinsic_replay_alone(self):
        b = self.trained()
        b.evidence = Evidence()
        b.links.activity[0] = 1.
        b.decay(400,rhythm(400))
        self.assertEqual(b.evidence.state(),Evidence().state())

    def test_contradiction(self):
        rows = reversal(42,rhythm(1200))
        self.assertLess(rows[1]["stable_old"],rows[0]["stable_old"])
        self.assertGreater(rows[10]["new"],rows[10]["old"])
        self.assertLess(rows[20]["new"],rows[20]["old"])

    def test_budget_and_session(self):
        c = fresh()
        c.hear("река")
        b = c.bank("A")
        for _ in range(8):
            teach(b,0,1)
        state = b.evidence.state()
        c.new_session("A")
        for i in range(12):
            c.hear("билет",str(i))
        self.assertEqual(b.evidence.state(),state)
        self.assertEqual(c.memory.context_slots,SLOTS*len(c.banks))
        self.assertLessEqual(c.memory.peak,200)

    def test_real_sleep_batch_independence(self):
        a,b = fresh(),fresh()
        for c in (a,b):
            c.hear("река")
            for _ in range(12):
                teach(c.banks["A"],0,1)
        initial = a.banks["A"].evidence.stable[1]
        a.advance(72.)
        for _ in range(720):
            b.advance(.1)
        self.assertGreater(a.banks["A"].evidence.stable[1],initial)
        self.assertEqual(a.banks["A"].links.state(),b.banks["A"].links.state())
        self.assertEqual(a.banks["A"].evidence.state(),b.banks["A"].evidence.state())

    def test_snapshot(self):
        with TemporaryDirectory() as d:
            for ext in ("json","safetensors"):
                p = Path(d)/("state."+ext)
                c = fresh()
                c.hear("лодка")
                for _ in range(12):
                    teach(c.banks["A"],0,1)
                c.save(p)
                new = Core63.load(p,backend="py")
                for core in (c,new):
                    core.advance(68)
                self.assertEqual(c.banks["A"].links.state(),new.banks["A"].links.state())
                self.assertEqual(c.banks["A"].evidence.state(),new.banks["A"].evidence.state())

    def test_migration(self):
        c = old()
        c.hear("река")
        teach(c.banks["A"],0,1)
        with TemporaryDirectory() as d:
            p = Path(d)/"old.json"
            c.save(p)
            new = Core63.load(p,backend="py")
            self.assertEqual(c.banks["A"].links.state(),new.banks["A"].links.state())
            self.assertEqual(new.banks["A"].evidence.state(),Evidence().state())

    def test_invalid_evidence(self):
        b = self.trained()
        for i,value in ((0,1),(1,Q),(1,-1),(1,True)):
            data = b.evidence.state()
            data["stable"][i] = value
            with self.assertRaises(ValueError):
                Evidence().restore(data,b.links)

    def test_invalid_depth(self):
        b = self.trained()
        state = b.links.state()
        with self.assertRaises(ValueError):
            b.decay(2,(C.c_float*2)(0.,float("nan")))
        self.assertEqual(state,b.links.state())


class NotebookTests(TestCase):
    def test_kaggle(self):
        p = ROOT/"kaggle_v63.ipynb"
        self.assertLess(p.stat().st_size,1000000)
        self.assertEqual(json.loads(p.read_text()),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(p),"exec")

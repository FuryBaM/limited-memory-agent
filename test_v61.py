import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v61_notebook import ROOT, notebook
from diagnose_v61 import fresh, probe, dynamics
from diagnose_v60 import fresh as old
from mara.dialogue55 import available
from mara.dialogue60 import Chunks60, SLOTS
from mara.dialogue61 import Chunks61, Core61, REGIMES
from mara.tensor_backend import LIB

X = [1.]+[0.]*31


@skipUnless(LIB.is_file(),"build libmara first")
class ExcitabilityTests(TestCase):
    def test_v60_controls(self):
        for regime,hold in (("fixed",2),("off",0)):
            a = Chunks60(hold=hold,variant="B")
            b = Chunks61(regime=regime)
            rng = Random(61)
            for _ in range(120):
                x = [rng.gauss(0,1) for _ in range(32)]
                self.assertEqual(a.respond(x,True),b.respond(x,True))
            self.assertEqual(a.state(),Chunks60.state(b))

    def test_repeat_allowed(self):
        for regime in ("fatigue","both"):
            b = Chunks61(count=1,regime=regime)
            for _ in range(40):
                self.assertEqual(b.respond(X,True)[0],0)
                self.assertEqual(b.control.writes,1)
                self.assertEqual(b.control.skipped,0)
            self.assertGreater(b.excitation[0].fatigue,.99)
            self.assertEqual(b.excitation[0].facilitation>0,regime=="both")

    def test_rank_and_evidence(self):
        b = Chunks61(count=2)
        b.weights.raw = b.weights.raw[:20]*2
        x = [1.]*32
        if b.respond(x)[1]<0:
            x = [-1.]*32
        _,score = b.respond(x)
        self.assertGreater(score,0)
        b.excitation[0].fatigue = .5
        self.assertEqual(b.respond(x),(1,score))
        b.excitation[0].facilitation = .75
        self.assertEqual(b.respond(x),(0,score))
        b.excitation[1].facilitation = 1
        self.assertEqual(b.respond(x,isolated=True),(0,score))

    def test_context_agreement(self):
        a,b = Chunks61(count=1),Chunks61(count=1)
        for m in (a,b):
            m.respond(X,True)
            self.assertEqual(m.excitation[0].facilitation,0)
        a.history.context[0] = 4096
        b.history.context[0] = -4096
        for m in (a,b):
            m.respond(X,True)
        self.assertEqual(a.excitation[0].facilitation,.5)
        self.assertEqual(b.excitation[0].facilitation,0)

    def test_readonly_idle_reset(self):
        b = Chunks61()
        for _ in range(5):
            b.respond(X,True)
        state = b.state()
        b.respond(X)
        b.respond(X,isolated=True)
        self.assertEqual(b.state(),state)
        b.decay(1)
        for key,ratio in (("fatigue",.75),("facilitation",.5)):
            for x,y in zip(state[key],b.state()[key]):
                self.assertAlmostEqual(x*ratio,y)
        b.reset()
        self.assertEqual(state["weights"],b.state()["weights"])
        self.assertFalse(any(b.state()["fatigue"]+b.state()["facilitation"]))

    def test_parity(self):
        banks = [Chunks61(simd=mode) for mode in available()]
        rng = Random(61)
        for _ in range(100):
            x = [rng.gauss(0,1) for _ in range(32)]
            self.assertEqual(len(set(b.respond(x,True) for b in banks)),1)
        for b in banks:
            self.assertEqual(b.state(),banks[0].state())

    def test_snapshot(self):
        with TemporaryDirectory() as d:
            for ext in ("json","safetensors"):
                for mode in REGIMES:
                    p = Path(d)/("state."+ext)
                    c = fresh(regime=mode)
                    for _ in range(3):
                        c.hear("река течёт")
                    c.save(p)
                    other = Core61.load(p,backend="py")
                    self.assertEqual(other.regime,mode)
                    for m in (c,other):
                        m.banks["A"].respond(X,True)
                    self.assertEqual(c.banks["A"].state(),other.banks["A"].state())

    def test_migrate(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"old.json"
            c = old()
            c.hear("река")
            c.save(p)
            new = Core61.load(p,backend="py")
            self.assertEqual(new.banks["A"].weights.raw,c.banks["A"].weights.raw)
            self.assertFalse(any(new.banks["A"].state()["fatigue"]))

    def test_invalid(self):
        for value in ([],[1.1]*8,[float("nan")]*8,[-1]*8):
            b = Chunks61()
            with self.assertRaises(ValueError):
                b.restore(dict(b.state(),fatigue=value))
        with self.assertRaises(ValueError):
            Chunks61(regime="missing")

    def test_isolation(self):
        c = fresh()
        c.hear("река","A")
        before = c.banks["A"].state()
        for i in range(12):
            c.hear("море",str(i))
        self.assertEqual(before,c.banks["A"].state())
        self.assertEqual(c.memory.context_slots,SLOTS*len(c.banks))
        self.assertLessEqual(c.memory.peak,200)

    def test_diagnostics(self):
        self.assertEqual(probe([1]),probe([1]))
        trace = dynamics("both")
        self.assertGreater(max(trace[11]["fatigue"]),max(trace[-1]["fatigue"]))


class NotebookTests(TestCase):
    def test_kaggle(self):
        p = ROOT/"kaggle_v61.ipynb"
        self.assertLess(p.stat().st_size,1000000)
        self.assertEqual(json.loads(p.read_text()),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(p),"exec")

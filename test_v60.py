import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v60_notebook import ROOT, notebook
from diagnose_v60 import baseline, fresh, probe
from mara.dialogue55 import available
from mara.dialogue60 import Chunks60, Core60, SLOTS
from mara.tensor_backend import LIB

X = [1.]+[0.]*31


@skipUnless(LIB.is_file(),"build libmara first")
class ContextTests(TestCase):
    def test_single_write_and_readonly(self):
        b=Chunks60()
        before=b.weights.raw
        self.assertEqual(len(before),8*(16+4))
        i,_=b.respond(X,True)
        self.assertEqual([j for j in range(8) if before[20*j:20*j+20]!=b.weights.raw[20*j:20*j+20]],[i])
        state=b.state()
        b.respond(X)
        b.respond(X,isolated=True)
        self.assertEqual(state,b.state())
        with self.assertRaises(ValueError):
            b.respond(X,True,isolated=True)

    def test_trace_uses_past(self):
        a,b=Chunks60(variant="A"),Chunks60(variant="B")
        first=a.respond(X)
        self.assertEqual(first,a.respond(X,True))
        self.assertEqual(first,b.respond(X,True))
        self.assertEqual(a.history.context[0],4096)
        self.assertNotEqual(list(a.history.context),list(b.history.context))
        self.assertFalse(any(a.history.eligible))

    def test_credit(self):
        a,b=Chunks60(count=1,hold=0),Chunks60(count=1,hold=0)
        for m in (a,b):
            for _ in range(10):
                m.respond(X,True)
            m.history.familiarity=0
        b.history.eligible[1]=16384
        self.assertEqual(a.respond(X,True),b.respond(X,True))
        self.assertNotEqual(a.weights.raw,b.weights.raw)

    def test_fade(self):
        for shift,target in ((2,12288),(3,14336)):
            b=Chunks60(shift=shift)
            b.history.context[:2]=[-16384,16384]
            b.decay(1)
            self.assertEqual(b.history.context[:2],[-target,target])
            b.decay(10000)
            self.assertFalse(any(b.history.context))

    def test_simd(self):
        rng=Random(60)
        banks=[Chunks60(simd=mode) for mode in available()]
        for _ in range(50):
            x=[rng.gauss(0,1) for _ in range(32)]
            responses=[b.respond(x,True) for b in banks]
            self.assertEqual(len(set(responses)),1)
        for b in banks:
            self.assertEqual(b.state(),banks[0].state())

    def test_context_only_boosts_supported_candidates(self):
        from mara.dialogue59 import Core59
        c=fresh()
        c.hear("дом")
        c.hear("лай")
        c.banks["A"].reset()
        def votes(cls):
            field=cls.event_type(c,"A","дом")
            contest=field.competition()
            field.activate(contest)
            return contest.activations
        before,after=votes(Core59),votes(Core60)
        self.assertEqual(set(before),set(after))
        self.assertGreater(after["лай"],before["лай"])

    def test_sessions(self):
        c=fresh()
        for sid in ("A","B"):
            c.hear("река",sid)
        self.assertEqual(c.memory.context_slots,2*SLOTS)
        state=c.banks["B"].state()
        c.new_session("A")
        self.assertEqual(c.banks["B"].state(),state)
        self.assertFalse(any(c.banks["A"].history.context))
        c.advance(14.)
        self.assertFalse(any(c.banks["B"].history.context))

    def test_snapshot(self):
        with TemporaryDirectory() as d:
            for ext in ("json","safetensors"):
                p=Path(d)/("state."+ext)
                baseline().save(p)
                c=Core60.load(p,backend="py")
                self.assertFalse(c.banks)
                for sid in ("A","B"):
                    c.hear("река течёт",sid)
                c.save(p)
                restored=Core60.load(p,backend="py")
                self.assertEqual(restored.memory.context_slots,2*SLOTS)
                for sid in ("A","B"):
                    self.assertEqual(c.banks[sid].state(),restored.banks[sid].state())

    def test_invalid(self):
        for key,value in (("context",[16385]*16),("weights","00"),("surprise",float("nan")),("rng",0)):
            b=Chunks60()
            with self.assertRaises(ValueError):
                b.restore(dict(b.state(),**{key:value}))

    def test_budget(self):
        c=fresh()
        for i in range(14):
            c.hear("река",str(i))
            self.assertLessEqual(c.memory.peak,200)
            self.assertEqual(c.memory.context_slots,len(c.banks)*SLOTS)

    def test_reproducible(self):
        self.assertEqual(probe([42],2),probe([42],2))


class NotebookTests(TestCase):
    def test_kaggle(self):
        p=ROOT/"kaggle_v60.ipynb"
        self.assertLess(p.stat().st_size,1000000)
        self.assertEqual(json.loads(p.read_text()),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(p),"exec")

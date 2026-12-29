import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v62_notebook import ROOT, notebook
from diagnose_v62 import fresh, previous, probes, reversal, wave
from mara.dialogue55 import available
from mara.dialogue60 import SLOTS
from mara.dialogue62 import Chunks62, Core62, Links
from mara.tensor_backend import LIB


@skipUnless(LIB.is_file(),"build libmara first")
class SynapseTests(TestCase):
    def test_signed_and_bounded(self):
        b = Chunks62()
        self.assertEqual(len(bytes(b.links.edges)),32)
        self.assertFalse(any(b.links.edges))
        for _ in range(40):
            b.reset()
            b.observe(1)
            b.observe(2)
        rows = b.links.matrix()
        self.assertGreater(rows[1][2],0)
        self.assertTrue(all(-7<=v<=7 for row in rows for v in row))
        self.assertLess(rows[2][1],0)
        self.assertTrue(all(row[i]==0 for i,row in enumerate(rows)))
        self.assertLess(b.probe(2)[1],0)

    def test_reversal(self):
        rows = reversal(42)
        for i in (9,29):
            self.assertGreater(rows[i][0],rows[i][1])
        self.assertGreater(rows[19][1],rows[19][0])

    def test_quiet_wave(self):
        w = wave()
        self.assertEqual(w["matrix"][0][2],0)
        for i in range(4):
            self.assertGreater(w["activity"][i][i],0)
            self.assertFalse(any(w["activity"][i][i+1:]))
        self.assertFalse(any(any(row) for row in w["after_rest"]))

    def test_no_reinforcement(self):
        b = Chunks62()
        for i in range(80):
            b.observe(i%6)
        old = b.links.matrix()
        b.decay(100)
        for a,z in zip(old,b.links.matrix()):
            for x,y in zip(a,z):
                self.assertLessEqual(abs(y),abs(x))
                self.assertGreaterEqual(x*y,0)
        self.assertLess(sum(map(abs,b.links.activity)),1e-5)

    def test_no_experience_when_modulation_zero(self):
        b = Chunks62()
        for i in range(25):
            b.observe(i%3,0)
        self.assertFalse(any(b.links.edges))

    def test_probe_isolated(self):
        b = Chunks62()
        b.observe(0)
        b.observe(1)
        b.reset()
        before = b.links.state()
        self.assertGreater(b.probe(0)[1],0)
        b.probe(0,3)
        b.respond([1]*32,isolated=True)
        self.assertEqual(b.links.state(),before)
        for cue in (-1,8):
            with self.assertRaises(ValueError):
                b.probe(cue)

    def test_replay_and_simd(self):
        banks = [Chunks62(simd=m) for m in available()]
        for i in range(40):
            for b in banks:
                b.respond([int(j==i%6) for j in range(32)],True)
                b.decay(2)
        for b in banks:
            self.assertEqual(b.links.state(),banks[0].links.state())

    def test_save_load(self):
        with TemporaryDirectory() as d:
            for ext in ("json","safetensors"):
                p = Path(d)/("state."+ext)
                c = fresh()
                for sid in ("A","B"):
                    c.hear("гитара",sid)
                    c.hear("струна",sid)
                c.save(p)
                new = Core62.load(p,backend="py")
                for sid in ("A","B"):
                    for core in (c,new):
                        core.banks[sid].decay(3)
                        core.banks[sid].observe(4)
                    self.assertEqual(c.banks[sid].links.state(),new.banks[sid].links.state())

    def test_v61(self):
        c = previous()
        c.hear("билет")
        with TemporaryDirectory() as d:
            p = Path(d)/"old.json"
            c.save(p)
            b = Core62.load(p,backend="py").banks["A"]
            self.assertFalse(any(b.links.edges))
            self.assertEqual(b.state(),c.banks["A"].state())

    def test_invalid_snapshot(self):
        for key,value in (("trace",[2]*8),("edges","88"*32),("edges","01"+"00"*31),
                          ("rng",0),("activity",[float("nan")]*8)):
            with self.assertRaises(ValueError):
                Links().restore(dict(Links(rng=1).state(),**{key:value}))

    def test_session_budget(self):
        c = fresh()
        c.hear("река","A")
        b = c.banks["A"]
        b.observe(1)
        b.observe(3)
        state = b.links.state()
        for i in range(12):
            c.hear("вагон",str(i))
        self.assertEqual(state,b.links.state())
        c.new_session("A")
        self.assertEqual(b.links.state()["edges"],state["edges"])
        self.assertFalse(any(b.links.trace))
        self.assertFalse(any(b.links.activity))
        self.assertEqual(c.memory.context_slots,SLOTS*len(c.banks))
        self.assertLessEqual(c.memory.peak,200)

    def test_controls(self):
        a = probes(range(5))
        self.assertEqual(a,probes(range(5)))
        for task in a["avg"].values():
            self.assertEqual(task["off"]["ties"],1)
            self.assertEqual(task["off"]["hit"],.5)


class NotebookTests(TestCase):
    def test_kaggle(self):
        p = ROOT/"kaggle_v62.ipynb"
        self.assertLess(p.stat().st_size,1000000)
        self.assertEqual(json.loads(p.read_text()),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(p),"exec")

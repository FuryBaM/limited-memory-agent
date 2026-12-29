import ctypes as C
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v64_notebook import ROOT, notebook
from diagnose_v64 import fresh, previous, physiology, sweep
from mara.dialogue63 import Chunks63
from mara.dialogue64 import Chunks64, Core64, entropy_words
from mara.tensor_backend import LIB


@skipUnless(LIB.is_file(),"build libmara first")
class NoiseTests(TestCase):
    def test_disabled_parity(self):
        a,b = Chunks63(),Chunks64(mode="off")
        d,_ = physiology(800)
        for m in (a,b):
            for i in range(30):
                m.observe(i%4)
            m.decay(800,d)
        self.assertEqual(a.links.state(),b.links.state())
        self.assertEqual(a.evidence.state(),b.evidence.state())

    def test_no_spontaneous_learning(self):
        b = Chunks64(mode="seeded",amplitude=1.)
        trace = b.decay(500,capture=True)
        self.assertGreater(max(trace),.5)
        self.assertLessEqual(max(map(abs,trace)),1.)
        self.assertFalse(any(b.links.edges))
        self.assertFalse(any(b.links.trace))
        self.assertFalse(any(b.evidence.pending))
        self.assertFalse(any(b.evidence.stable))

    def test_paired_memory(self):
        d,g = physiology(800)
        states = []
        for mode in ("off","seeded","entropy","adaptive"):
            b = Chunks64(mode=mode)
            for _ in range(10):
                b.reset()
                b.observe(2)
                b.observe(3)
            b.decay(800,d,gains=g)
            states.append((b.links.rng,bytes(b.links.edges),bytes(b.evidence),b.state()))
        self.assertTrue(all(s==states[0] for s in states))

    def test_gain(self):
        b = Chunks64(mode="adaptive")
        b.decay(2,gains=(C.c_float*2)(0,0))
        self.assertFalse(any(b.links.activity))
        b.decay(1,gains=(C.c_float*1)(1))
        self.assertTrue(any(b.links.activity))

    def test_replay_chunk_boundaries(self):
        a,b = Chunks64(mode="entropy"),Chunks64(mode="entropy")
        tape = bytes(range(32))
        a.decay(193,tape=tape)
        for n in (1,62,1,1,127,1):
            length = 8*b.word_count(n)
            b.decay(n,tape=tape[:length])
            tape = tape[length:]
        self.assertFalse(tape)
        self.assertEqual(a.links.state(),b.links.state())
        self.assertEqual(bytes(a.noise),bytes(b.noise))

    def test_fallback(self):
        with patch("mara.dialogue64.native64") as lib:
            lib.return_value.mara_entropy64.return_value = 0
            with patch("mara.dialogue64.os.urandom",return_value=b"x"*24):
                self.assertEqual(entropy_words(3),(b"x"*24,0))

    def test_snapshot(self):
        with TemporaryDirectory() as d:
            for ext in ("json","safetensors"):
                c = fresh(mode="seeded",amplitude=.02)
                c.hear("река")
                c.advance(1.1)
                p = Path(d)/("state."+ext)
                c.save(p)
                restored = Core64.load(p,backend="py")
                c.advance(7)
                restored.advance(7)
                self.assertEqual(c.dump_internal()["noise"],restored.dump_internal()["noise"])
                self.assertEqual(c.banks["A"].links.state(),restored.banks["A"].links.state())

    def test_migration(self):
        c = previous()
        c.hear("река")
        with TemporaryDirectory() as d:
            p = Path(d)/"v63.json"
            c.save(p)
            loaded = Core64.load(p,backend="py")
            self.assertEqual(loaded.banks["A"].links.state(),c.banks["A"].links.state())

    def test_live_isolation(self):
        a,b = fresh(),fresh()
        for m in (a,b):
            for sid in ("A","B"):
                m.hear("река",sid)
        a.advance(2.)
        for _ in range(20):
            b.advance(.1)
        self.assertEqual(a.banks["A"].links.state(),b.banks["A"].links.state())
        self.assertNotEqual(a.banks["A"].noise.rng,a.banks["B"].noise.rng)
        self.assertLessEqual(a.memory.peak,200)

    def test_invalid(self):
        for amp in (-.1,float("nan"),2):
            with self.assertRaises(ValueError):
                Chunks64(amplitude=amp)
        b = Chunks64(mode="entropy")
        before = bytes(b.noise)
        with self.assertRaises(ValueError):
            b.decay(65,tape=bytes(8))
        with self.assertRaises(ValueError):
            b.decay(2,depths=(C.c_float*2)(1,2))
        self.assertEqual(bytes(b.noise),before)

    def test_sweep_replay(self):
        r = sweep([3,4],(.03,),ticks=129)
        with patch("mara.dialogue64.entropy_words",side_effect=AssertionError):
            self.assertEqual(sweep([],replay=r),r)
        for row in r["summary"].values():
            for k in ("direct","chain","weak"):
                self.assertEqual(sum(row[k][key] for key in ("wins","ties","losses")),24)


class NotebookTests(TestCase):
    def test_kaggle(self):
        p = ROOT/"kaggle_v64.ipynb"
        self.assertLess(p.stat().st_size,1000000)
        self.assertEqual(json.loads(p.read_text()),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(p),"exec")

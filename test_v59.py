import ctypes as C
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v59_notebook import ROOT, notebook
from diagnose_v59 import bench, fresh, old, tanh_error
from mara.dialogue55 import available,select
from mara.dialogue56 import Rhythm,transitions
from mara.dialogue58 import Row,control,check
from mara.dialogue59 import Core59,Chunks59,Nibbles,native59,convert
from mara.tensor_backend import LIB


@skipUnless(LIB.is_file(),"build libmara first")
class PackedTests(TestCase):
    def test_transpose(self):
        raw = Random(59).randbytes(20*53)
        buf = C.create_string_buffer(raw,len(raw))
        convert(buf)
        for j in range(0,len(raw),20):
            self.assertEqual(buf[j:j+4],raw[j:j+4])
            for i in range(32):
                code=sum(((raw[j+4+4*k+i//8]>>(i%8))&1)<<k for k in range(4))
                self.assertEqual(code,(buf.raw[j+4+i//2]>>(4*(i%2)))&15)
        convert(buf,False)
        self.assertEqual(buf.raw,raw)

    def test_worst_integer_norm_and_signed_dot(self):
        for mode in available():
            bank = Chunks59(count=1,simd=mode)
            import struct
            bank.weights.raw=struct.pack("<f",1.)+bytes([0xf7]*16)
            i,score=bank.respond([1,-1]*16)
            self.assertEqual(i,0)
            self.assertAlmostEqual(score,1.,places=6)
            self.assertAlmostEqual(bank.respond([-1,1]*16)[1],-1.,places=6)

    def test_bank_replay(self):
        rng=Random(59)
        banks=[Chunks59(simd=k) for k in available()]
        for _ in range(100):
            v=[rng.uniform(-1,1) for _ in range(32)]
            result=[(b.respond(v,True),b.weights.raw,b.control.rng) for b in banks]
            self.assertEqual(len(set(result)),1)

    def test_approximation(self):
        for mode in available():
            self.assertLess(tanh_error(mode)["max_abs"],.0001)

    def test_isa_and_tails(self):
        for n in (1,17,65,203):
            bench(n,2)

    def test_zero_signal_and_refractory(self):
        s,c=Rhythm(energy=1),control(59,1,2)
        rows=(Row*2)()
        rows[0].cooldown=1
        rows[0].inner[0]=1.
        check(native59().mara_rest59(select("auto"),1,2,C.byref(s),rows,
                                     (C.c_double*2)(),C.byref(c),3))
        self.assertEqual((c.reads,c.writes,c.winners,c.skipped),(0,0,0,1))
        self.assertGreater(rows[1].inner[1],0)
        self.assertEqual(rows[0].cooldown,0)

    def test_migration_and_resume(self):
        with TemporaryDirectory() as d:
            for ext in ("json","safetensors"):
                p=Path(d)/("state."+ext)
                source=old(59)
                for w in "лес звук шум дом звук лай".split():
                    source.hear(w)
                source.advance(.7)
                source.save(p)
                a=Core59.load(p,backend="py")
                self.assertEqual(source.dump_internal(),a.dump_internal()["base"])
                self.assertTrue(any(isinstance(r.origin,Nibbles) for r in transitions(a.associative)))
                a.advance(1.27)
                a.save(p)
                b=Core59.load(p,backend="py")
                a.advance(1.1)
                for _ in range(11):
                    b.advance(.1)
                self.assertEqual(a.dump_internal(),b.dump_internal())
                self.assertEqual(a.hear("дом"),b.hear("дом"))

    def test_flags(self):
        for flags in (True,4,-1):
            with self.assertRaises(ValueError):
                fresh(flags=flags)


class NotebookTests(TestCase):
    def test_notebook(self):
        p=ROOT/"kaggle_v59.ipynb"
        self.assertLess(p.stat().st_size,1000000)
        self.assertEqual(json.loads(p.read_text()),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),"v59","exec")

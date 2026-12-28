import ctypes as C
import json
from math import fsum
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v54_notebook import ROOT, notebook
from diagnose_v54 import fresh
from mara.dialogue53 import Core53, transitions
from mara.dialogue54 import Core54, Sliced, native
from mara.precision import Packed, encode
from mara.tensor_backend import LIB


def planes(values):
    acc = [0]*4
    for i,x in enumerate(values):
        for b in range(4):
            acc[b] |= (((abs(x)+8*(x<0))>>b)&1)<<i
    return (C.c_uint64*4)(*acc)


@skipUnless(LIB.is_file(), "build libmara first")
class PlaneTests(TestCase):
    def test_signed_masks(self):
        rng = Random(54)
        for _ in range(100):
            a = [rng.randrange(-7,8) for _ in range(64)]
            changes = [rng.randrange(-1,2) for _ in a]
            up,down = [sum(1<<i for i,d in enumerate(changes) if d==v) for v in (1,-1)]
            block = planes(a)
            self.assertEqual(native().mara_slice_update(block,up,down),0)
            target = [max(-7,min(7,x+d)) for x,d in zip(a,changes)]
            self.assertEqual(list(block),list(planes(target)))
            result = C.c_int64()
            self.assertEqual(native().mara_slice_dot(block,planes(a),C.byref(result)),0)
            self.assertEqual(result.value,sum(x*y for x,y in zip(a,target)))
        self.assertNotEqual(native().mara_slice_update(block,1,1),0)

    def test_packing_and_projection(self):
        rng = Random(123)
        query = [rng.uniform(-1,1) for _ in range(32)]
        for n in (32,1024):
            for mode in ("int4","int4_sr"):
                values = [rng.uniform(-1,1) for _ in range(n)]
                if n>32:
                    values[32:64] = [0.]*32
                a,b = Random(42),Random(42)
                ref = Packed(mode,encode(mode,values,a))
                actual = Sliced.pack(mode,values,b)
                self.assertEqual(a.getstate(),b.getstate())
                self.assertEqual(tuple(ref),tuple(actual))
                self.assertEqual(Sliced.transpose(ref).data,actual.data)
                v = tuple(ref)
                projection = actual.matvec(query) if n==1024 else [actual.dot32(query)]
                for i,x in enumerate(projection):
                    self.assertAlmostEqual(x,fsum(y*z for y,z in zip(v[32*i:],query)),places=12)

    def test_near_zero_preserves_rounding_stream(self):
        x = (1., .1, -1., -.1)+(0.,)*28
        weights = (1.,)*4+(0.,)*28
        a = Sliced.pack("int4_sr", weights, Random(202))
        b = Packed("int4_sr", encode("int4_sr", weights, Random(202)))
        self.assertEqual(a.dot32(x), sum(u*v for u,v in zip(b,x)))

    def test_migrate_and_resume(self):
        for mode in ("mixed","int4_sr"):
            a = fresh(42,mode,202,Core53)
            for word in ("дом","звук","лай","дом","звук"):
                a.hear(word)
            a.advance(.7)
            with TemporaryDirectory() as d:
                p = Path(d)/"state.json"
                a.save(p)
                b = Core54.load(p,backend="py")
                self.assertEqual(a.payload(),b.payload())
                self.assertEqual(a.associative.semantic.dump(),b.associative.semantic.dump())
                self.assertTrue(any(isinstance(r.residual,Sliced) for r in transitions(b.associative)))
                for ext in ("json","safetensors"):
                    p = Path(d)/("state."+ext)
                    b.save(p)
                    c = Core54.load(p,backend="py")
                    for model in (b,c):
                        model.advance(.5)
                        model.hear("дом")
                    self.assertEqual(b.dump_internal(),c.dump_internal())

    def test_corrupt_snapshot(self):
        c = fresh(5100,"int4")
        c.hear("лес")
        c.hear("шум")
        c.advance(1)
        data = c.dump_internal()
        data["state"]["packed"][0][1] = "00"
        with self.assertRaises(ValueError):
            c.restore_internal(data)


class NotebookTests(TestCase):
    def test_document(self):
        path = ROOT/"kaggle_v54.ipynb"
        self.assertLess(path.stat().st_size, 1000000)
        self.assertEqual(json.loads(path.read_text()),notebook())
        for entry in notebook()["cells"]:
            if entry["cell_type"] == "code":
                compile("".join(entry["source"]), "v54", "exec")

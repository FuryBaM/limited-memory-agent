import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v55_notebook import ROOT, notebook
from diagnose_v55 import bank, benchmark, cycle, fresh
from mara.dialogue54 import Core54, Sliced
from mara.dialogue55 import Core55, Matrix, NAMES, available, select, transitions
from mara.tensor_backend import LIB


@skipUnless(LIB.is_file(), "build libmara first")
class SimdTests(TestCase):
    def test_dispatch(self):
        paths = available()
        self.assertIn("scalar", paths)
        self.assertEqual(NAMES[select("auto")], paths[-1])
        for mode in set(NAMES[1:])-set(paths):
            with self.assertRaises(ValueError):
                select(mode)

    def test_tail_and_masks(self):
        for n in (1,31,63,64,65,256,511,512,513,1537,10000):
            w, x, gate = bank(n)
            reference = w[:]
            expected = cycle("scalar",n,reference,x,gate)
            for mode in available():
                actual = w[:]
                self.assertEqual(cycle(mode,n,actual,x,gate),expected)
                self.assertEqual(actual,reference)
            gate[0] = gate[len(gate)//2] = 1
            before = w[:]
            with self.assertRaises(ValueError):
                cycle("auto",n,w,x,gate)
            self.assertEqual(w,before)

    def test_benchmark(self):
        row = benchmark(10000,2)
        self.assertEqual(row["bytes"],5024)
        self.assertEqual(set(row["us"]),set(available()))
        self.assertTrue(all(t>0 for t in row["us"].values()))

    def test_residual_projection_and_credit(self):
        rng = Random(55)
        for mode in ("int4","int4_sr"):
            weights = [rng.uniform(-.5,.5) for _ in range(1024)]
            weights[64:96] = [0.]*32
            src = Sliced.pack(mode,weights,rng)
            x = [rng.uniform(-1,1) for _ in range(32)]
            err = [rng.uniform(-1,1) for _ in range(32)]
            err[2] = 0.
            ref_rng = Random(101)
            expected = Sliced.pack(mode,[a+.15*err[i//32]*x[i%32]
                                         for i,a in enumerate(src)],ref_rng)
            for name in available():
                r = Random(101)
                m = Matrix(src,select(name))
                self.assertEqual(m.matvec(x),src.matvec(x))
                updated = m.apply(m.adjusted(x,err,.15),r)
                self.assertEqual(updated.data,expected.data)
                self.assertEqual(r.getstate(),ref_rng.getstate())

    def test_v54_snapshot_resume(self):
        with TemporaryDirectory() as tmp:
            for ext in ("json","safetensors"):
                core = fresh(5103,"int4_sr","v54",202)
                for word in ("дом","звук","лай","дом","звук"):
                    core.hear(word)
                p = Path(tmp)/("state."+ext)
                core.save(p)
                core = Core54.load(p,backend="py")
                restored = Core55.load(p,backend="py")
                for mode in available():
                    restored.set_simd(mode)
                    for r in transitions(restored.associative):
                        if r.residual:
                            self.assertIsInstance(r.residual,Matrix)
                            self.assertEqual(r.residual.isa,select(mode))
                    self.assertEqual(core.hear("шум"),restored.hear("шум"))
                    core.advance(.4)
                    restored.advance(.4)
                    self.assertEqual(core.dump_internal(),restored.dump_internal())
                restored.save(p)
                self.assertEqual(Core54.load(p,backend="py").dump_internal(),core.dump_internal())


class NotebookTests(TestCase):
    def test_document(self):
        path = ROOT/"kaggle_v55.ipynb"
        self.assertLess(path.stat().st_size,1000000)
        self.assertEqual(json.loads(path.read_text()),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]),"v55","exec")

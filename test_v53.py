import json
from math import hypot
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from unittest import TestCase

from build_v53_notebook import ROOT, notebook
from diagnose_v52 import fresh as previous
from diagnose_v53 import fresh
from mara.dialogue53 import Core53, FIELDS, transitions
from mara.precision import MODES, SIZE, LEVELS, Packed, encode, decode, e2m1


class PrecisionTests(TestCase):
    def test_e2m1(self):
        values = LEVELS + tuple(-x for x in LEVELS)
        self.assertEqual(decode("fp4", encode("fp4", values*2, None)), values*2)
        self.assertEqual([e2m1(v) for v in (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)],
                         [0, 2, 2, 4, 4, 6, 6])
        self.assertEqual(encode("fp4", (6., -6.)*16, None)[4:], bytes([0xf7])*16)

    def test_layout_and_scales(self):
        for mode, size in SIZE.items():
            x = (0.,)*32+(1., -1.)*16+(1e-5, -1e-5)*16+(0.,)*(1024-96)
            raw = encode(mode, x, Random(42))
            self.assertEqual(len(raw), 32*size)
            y = decode(mode, raw)
            self.assertEqual(y[:32], x[:32])
            self.assertAlmostEqual(y[32], 1., places=6)
            self.assertAlmostEqual(y[65], -1e-5, places=7)
            self.assertEqual(y[96:], x[96:])

    def test_stochastic(self):
        def sample(seed):
            rng = Random(seed)
            return [decode("int4_sr", encode("int4_sr", (7., .2)*16, rng))[1]
                    for _ in range(1500)]
        s = sample(42)
        self.assertEqual(s, sample(42))
        self.assertAlmostEqual(mean(s), .2, delta=.04)

    def test_storage(self):
        for mode in MODES:
            core = fresh(5100, mode)
            for word in ("звук","лай","звук","лай"):
                core.hear(word)
            core.advance(.2)
            rows = transitions(core.associative)
            values = [getattr(r,k) for r in rows for k in FIELDS if getattr(r,k)]
            self.assertTrue(all(isinstance(v, Packed) for v in values))
            self.assertEqual(core.payload(), sum(len(v.data) for v in values))
            for v in values:
                if len(v) == 32:
                    self.assertLessEqual(hypot(*v), 1.0000001)
            grown = core.associative.resized(512)
            self.assertEqual(transitions(grown)[0].origin.data, rows[0].origin.data)

    def test_rng_resume(self):
        with TemporaryDirectory() as folder:
            for suffix in ("json", "safetensors"):
                core = fresh(5102, "int4_sr")
                for word in ("дом","звук","лай"):
                    core.hear(word)
                core.advance(.5)
                path = Path(folder)/("test."+suffix)
                core.save(path)
                clone = Core53.load(path, backend="py")
                self.assertEqual(core.dump_internal(), clone.dump_internal())
                for c in (core, clone):
                    c.advance(.5)
                    c.hear("звук")
                self.assertEqual(core.dump_internal(), clone.dump_internal())

    def test_legacy(self):
        with TemporaryDirectory() as folder:
            c = previous()
            c.hear("плавать")
            c.hear("река")
            c.advance(.2)
            path = Path(folder)/"state.json"
            c.save(path)
            loaded = Core53.load(path, backend="py")
            self.assertEqual(loaded.precision, "mixed")
            self.assertGreater(loaded.payload(), 0)
            data = loaded.dump_internal()
            data["packed"][0][1] = "ff"
            with self.assertRaises(ValueError):
                loaded.restore_internal(data)

    def test_notebook(self):
        p = ROOT/"kaggle_v53.ipynb"
        self.assertEqual(json.loads(p.read_text()), notebook())
        self.assertLess(p.stat().st_size, 1000000)

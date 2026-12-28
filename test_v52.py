import ast
import inspect
import json
from math import exp, hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from build_v52_notebook import ROOT, notebook
from diagnose_v52 import evaluate, fresh
from mara import inhibition
from mara.dialogue52 import Core52, transitions
from mara.semantic import Trace

X = (1.,)+(0.,)*31
Y = (0.,1.)+(0.,)*30


class InhibitionTests(TestCase):
    def test_continuous(self):
        tree = ast.parse(inspect.getsource(inhibition))
        self.assertFalse(any(isinstance(n, (ast.If, ast.IfExp, ast.Match)) for n in ast.walk(tree)))
        self.assertEqual(inhibition.load(inhibition.adapt((), X, 0., 0., 1., 1.), X), 0.)

    def test_credit(self):
        low, high = [inhibition.adapt((), X, .2, 0., error, .9) for error in (.1, .9)]
        self.assertGreater(high[0], low[0])
        self.assertEqual(inhibition.load(high, Y), 0.)
        for _ in range(100):
            high = inhibition.adapt(high, X, .2, 0., .9, .9)
        self.assertLessEqual(hypot(*high), 1.)
        self.assertLess(inhibition.adapt(high, X, .2, 1., .9, .9)[0], high[0])
        self.assertAlmostEqual(inhibition.fade(high, 120)[0], high[0]/exp(1))

    def test_readout_and_isolation(self):
        c = fresh()
        c.hear("море")
        c.hear("шум")
        c.hear("лес", "B")
        row, = transitions(c.associative)
        x = c.event_type(c, "A", "дом").encode("дом")
        row.hypothesis = row.inhibition = x
        s = c.signals("дом")["шум"]
        self.assertAlmostEqual(s["inhibition"], 8.)
        self.assertAlmostEqual(s["activity"], s["excitation"]/9)
        self.assertEqual(c.hypotheses("дом")["шум"], s["activity"])
        self.assertEqual(c.signals("дом", "B"), {})
        self.assertEqual(row.hypothesis, x)

    def test_snapshot_and_freeze(self):
        c = fresh()
        c.hear("облако")
        c.hear("дождь")
        row, = transitions(c.associative)
        row.inhibition = X
        with TemporaryDirectory() as d:
            for ext in ("json", "safetensors"):
                path = Path(d)/("state."+ext)
                c.save(path)
                copy = Core52.load(path, backend="py")
                saved, = transitions(copy.associative)
                self.assertEqual(saved.inhibition, X)
                copy.field.plastic_frozen = True
                copy.advance(1)
                self.assertEqual(saved.inhibition, X)
                copy.field.plastic_frozen = False
                copy.advance(1)
                self.assertAlmostEqual(saved.inhibition[0], exp(-1/120))

    def test_corrupt(self):
        for v in ([1]*32, [float("nan")]*32, [.1]):
            with self.assertRaises(ValueError):
                Trace("A","x","y","z",.1,.1,inhibition=v)

    def test_reversal(self):
        report = evaluate([5101])
        rev = report["summary"]["reverse"]
        base, active = rev["v51"], rev["v52"]
        for key in ("energy","activity","excitation"):
            self.assertEqual(base[key][0], active[key][0])
        self.assertLess(active["activity"][5],base["activity"][5])
        self.assertGreater(active["excitation"][5],active["activity"][5])
        self.assertGreater(active["inhibition"][6], active["inhibition"][12])
        self.assertGreater(active["activity"][12],active["activity"][6])
        self.assertEqual(report["summary"]["stable"]["v52"]["inhibition"][0], 0.)

    def test_notebook(self):
        p = ROOT/"kaggle_v52.ipynb"
        self.assertEqual(json.loads(p.read_text()), notebook())
        self.assertLess(p.stat().st_size, 1000000)

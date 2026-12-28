import ast
import inspect
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from build_v51_notebook import ROOT, notebook
from diagnose_v51 import fresh, evaluate, evidence
from mara import hypothesis
from mara.dialogue51 import Core51, transitions
from mara.semantic import Trace


class HypothesisTests(TestCase):
    def chain(self):
        core = fresh()
        for text in ("Барсик", "плавать", "вода", "река"):
            core.hear(text)
        return core

    def test_physics(self):
        tree = ast.parse(inspect.getsource(hypothesis))
        self.assertFalse(any(isinstance(n, (ast.If, ast.IfExp, ast.Match)) for n in ast.walk(tree)))
        x = (1.,)+(0.,)*31
        w = (.4,)+(0.,)*31
        self.assertGreater(hypot(*hypothesis.feedback(w, x, 1, .6)), .4)
        self.assertLess(hypot(*hypothesis.feedback(w, x, 0, .6)), .4)
        self.assertEqual(hypothesis.feedback(hypothesis.ZERO, x, 1, .6), hypothesis.ZERO)

    def test_rest_and_isolation(self):
        c = self.chain()
        before = evidence(c), len(c.associative), c.memory.clock
        self.assertEqual(c.hypotheses("Барсик"), {})
        c.advance(80)
        self.assertEqual(before, (evidence(c), len(c.associative), c.memory.clock))
        self.assertGreater(c.hypotheses("Барсик")["река"], .01)
        self.assertTrue(all(hypot(*v)<=1.000001 for r in transitions(c.associative)
                            for v in (r.origin, r.hypothesis)))
        c.hear("Барсик", "B")
        self.assertEqual(c.hypotheses("Барсик", "B"), {})

    def test_no_self_excitation(self):
        r = Trace("A","@next42","x","y",.5,.1,hypothesis=(1.,)+(0.,)*31)
        cost = hypothesis.step([r], {"x": hypothesis.ZERO}, .1, 4.)
        self.assertLess(hypot(*r.hypothesis), 1.)
        self.assertEqual(r.origin, hypothesis.ZERO)
        self.assertGreater(cost, 0.)

    def test_resume(self):
        c = self.chain()
        c.advance(63)
        with TemporaryDirectory() as d:
            for suffix in ("json", "safetensors"):
                p = Path(d)/("v51."+suffix)
                c.save(p)
                other = Core51.load(p, backend="py")
                c.advance(.5)
                other.advance(.5)
                self.assertEqual(c.hypotheses("Барсик"), other.hypotheses("Барсик"))
                self.assertEqual(c.energy, other.energy)

    def test_validation(self):
        for v in ([1]*32, [float("nan")]*32, [.1]):
            with self.assertRaises(ValueError):
                Trace("A","x","y","z",.1,.1,origin=v)

    def test_paired_probe(self):
        p = evaluate([5100])["pairs"][0]
        self.assertGreater(p["cost"],0)
        for case in p["cases"].values():
            a,b = case["keep"][0],case["erase"][0]
            self.assertEqual(a["energy"], b["energy"])
            self.assertEqual(b["guess"],0.)
            self.assertEqual(a["strength"],0.)
            self.assertEqual(b["strength"],0.)
        self.assertEqual(p["cases"]["confirm"]["keep"][0]["answer"],
                         p["cases"]["refute"]["keep"][0]["answer"])

    def test_notebook(self):
        p = ROOT/"kaggle_v51.ipynb"
        self.assertEqual(json.loads(p.read_text()), notebook())
        self.assertLess(p.stat().st_size, 1000000)

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v67_notebook import ROOT, notebook
from diagnose_v66 import fresh as previous
from diagnose_v67 import fresh
from mara.dialogue67 import Core67, dot, adapt, FEATURES
from mara.dialogue65 import GAMMA
from mara.tensor_backend import LIB


def known(**kw):
    c = fresh(**kw)
    for a in (0,1):
        c.choose(0,[a])
        c.settle(1,0.,0.)
    return c


class ContextTests(TestCase):
    def test_learning_by_prediction_error(self):
        w = [0.,0.]
        x = (.6,.8)
        adapt(w,x,1.,.25)
        self.assertAlmostEqual(dot(w,x),.25)
        adapt(w,x,0.,.25)
        self.assertAlmostEqual(dot(w,x),.1875)

    def test_notebook(self):
        p = ROOT/"kaggle_v67.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")


@skipUnless(LIB.is_file(),"build libmara first")
class ContextCoreTests(TestCase):
    def test_credit_uses_original_context(self):
        c = known()
        old = deepcopy(c.weights)
        d = c.choose(0,[0,1])
        x = c.context
        c.settle(1,.2,.1)
        c.choose(1,[1])
        self.assertEqual(c.weights,old)
        self.assertEqual(c.context,x)
        c.settle(None,.6,.3)
        self.assertAlmostEqual(dot(x,x),1.)
        rate = .22*c.chemistry.plasticity
        for w,target in zip(c.weights[d.depth],(.2+GAMMA*.6,.1+GAMMA*.3)):
            for v,a in zip(w,x):
                self.assertAlmostEqual(v,rate*target*a)
        self.assertEqual([i for i,w in enumerate(c.weights) if w!=old[i]],[d.depth])

    def test_constant(self):
        c = known(contextual=False)
        for _ in range(6):
            c.choose(0,[0,1])
            c.settle(None,1.,0.)
        self.assertEqual(c.context,(1.,)+(0.,)*(len(FEATURES)-1))
        for pair in c.weights:
            for row in pair:
                self.assertFalse(any(row[1:]))

    def test_context_can_reverse_depth_preference(self):
        c = known()
        for depth,sign in ((1,-1),(3,1)):
            c.estimates[depth].visits = 10
            c.weights[depth][0][FEATURES.index("dopamine")] = sign
        for sign in (-1,1):
            c.chemistry.dopamine = sign
            c._prepare_context(list(c.experience.values()),.5)
            p = c.distribution(2,.5)
            self.assertGreater(sign*(p[3]-p[1]),0.)

    def test_frozen(self):
        c = known()
        c.field.frozen = True
        old = deepcopy(c.weights)
        c.choose(0,[0,1])
        c.settle(None,1.,0.)
        self.assertEqual(c.weights,old)

    def test_snapshot_and_cancel(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                c = known()
                p = Path(td)/("state."+ext)
                for _ in range(5):
                    c.choose(0,[0,1])
                    c.settle(None,.8,.2)
                c.save(p)
                q = Core67.load(p,backend="py")
                self.assertEqual(c.weights,q.weights)
                self.assertEqual(c.memory.used,q.memory.used)
                self.assertEqual(c.choose(0,[0,1]),q.choose(0,[0,1]))
                self.assertEqual(c.context,q.context)
                c.save(p)
                with self.assertRaises(RuntimeError):
                    Core67.load(p,backend="py").settle(None,1.,0.)

    def test_migration(self):
        c = previous()
        c.estimates[1].update(.5,.2,3,1.)
        q = fresh()
        q.restore_internal(c.dump_internal())
        self.assertEqual(q.weights[1][0][0],.5)
        self.assertEqual(q.weights[1][1][0],.2)

    def test_invalid_snapshot(self):
        for v in (float("nan"),1e6,True):
            data = fresh().dump_internal()
            data["weights"][0][0][0] = v
            with self.assertRaises(ValueError):
                fresh().restore_internal(data)

    def test_memory(self):
        c = fresh(limit=66)
        for i in range(64):
            c.choose(i//8,[i%8])
            c.settle(i%8,0.,0.)
        self.assertLessEqual(c.memory.peak,66)
        self.assertLess(len(c.experience),64)

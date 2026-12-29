import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v69_notebook import ROOT, notebook
from diagnose_v69 import fresh, previous, trial, TEST, GRID, evaluate, Paths
from mara.dialogue69 import Core69, Laws
from mara.tensor_backend import LIB


def known(**kw):
    c = fresh(**kw)
    for a in (0,1):
        c.choose(0,[a])
        c.settle(a+1,0.,0.)
        c.choose(a+1,[0])
        c.settle(None,float(a),float(1-a))
    return c


def two(c):
    with patch("mara.dialogue68.probability",side_effect=[1.,1.,0.]):
        d = c.choose(0,[0,1])
    c.settle(d.action+1,0.,0.)
    c.choose(d.action+1,[0])
    return d


class TestDesign(TestCase):
    def test_grid_and_splits(self):
        self.assertEqual(len(set(GRID)),16)
        with self.assertRaises(ValueError):
            evaluate([0],[0,1])
        with self.assertRaises(ValueError):
            evaluate([0],[1,1])

    def test_validation(self):
        for kw in (dict(trace=1.2),dict(eta=0.),dict(meta=float("nan")),dict(temperature=0.)):
            with self.assertRaises(ValueError):
                Laws(**kw)

    def test_common_randomness(self):
        for w in TEST.values():
            a,b = Paths(5,w),Paths(5,w)
            for _ in range(150):
                self.assertEqual(a.reset(),b.reset())
                self.assertEqual((a.slip,a.side),(b.slip,b.side))
                for env,j in ((a,0),(b,-1)):
                    while env.observe():
                        env.step(env.observe()[1][j])

    def test_notebook(self):
        p = ROOT/"kaggle_v69.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")


@skipUnless(LIB.is_file(),"build libmara first")
class TestCredit(TestCase):
    def test_trace(self):
        c = known(laws=Laws(trace=.75))
        before = deepcopy(c.margins)
        d = two(c)
        self.assertEqual(before,c.margins)
        c.settle(None,float(d.action),float(1-d.action))
        a,b = c.feedback
        self.assertAlmostEqual(a["credit"],a["reward"]+.75*b["reward"])
        self.assertEqual(b["credit"],b["reward"])
        self.assertEqual(c.fast_loss,c.slow_loss)
        self.assertNotEqual(c.margins,before)

    def test_delayed_gain_and_boundaries(self):
        c = known(laws=Laws(trace=.9))
        c.inputs = [(1.,)+(0.,)*(len(c.margins[0])-1)]*2
        c.feedback = [dict(reward=-.01),dict(reward=.13)]
        c._learn_passes()
        self.assertGreater(c.margins[0][0],0.)
        c.feedback = [dict(reward=-.01)]
        c._learn_passes()
        self.assertEqual(c.feedback[0]["credit"],-.01)

    def test_meta_direction_and_limits(self):
        c = known(laws=Laws(meta=1.))
        c.inputs = [(1.,)+(0.,)*(len(c.margins[0])-1)]
        c.feedback = [dict(reward=0.)]
        c.fast_loss = c.slow_loss = .5
        c._learn_passes()
        self.assertGreater(c.eta,c.laws.eta)
        for _ in range(60):
            c._learn_passes()
        self.assertEqual(c.eta,.6)
        for i in range(60):
            c.feedback = [dict(reward=(-1.)**i)]
            c._learn_passes()
        self.assertEqual(c.eta,.02)

    def test_v68_parity(self):
        legacy = trial(None,2,TEST["unequal"])
        current = trial(Laws(trace=0.,meta=0.),2,TEST["unequal"])
        for k in ("avg","early","phases","recall","kept","survivors"):
            self.assertEqual(legacy[k],current[k])
        self.assertEqual(current["survivors"],current["records"])
        self.assertLess(current["kept"],current["original"])
        self.assertLess(current["recall"][-1],current["recall"][0])

    def test_frozen(self):
        c = known()
        c.field.frozen = True
        before = deepcopy(c.margins)
        two(c)
        c.settle(None,.4,.2)
        self.assertEqual(before,c.margins)
        self.assertIsNone(c.fast_loss)

    def test_resume(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                p = Path(td)/("state."+ext)
                c = known(laws=GRID[0])
                for _ in range(2):
                    two(c)
                    c.settle(None,.8,.2)
                c.save(p)
                q = Core69.load(p,backend="py")
                self.assertEqual(c.laws,q.laws)
                self.assertEqual(c.memory.used,q.memory.used)
                self.assertEqual((c.fast_loss,c.slow_loss,c.eta),(q.fast_loss,q.slow_loss,q.eta))
                self.assertEqual(c.choose(0,[0,1]),q.choose(0,[0,1]))
                c.save(p)
                with self.assertRaises(RuntimeError):
                    Core69.load(p,backend="py").settle(None,1.,0.)

    def test_migration(self):
        c = previous()
        c.choose(0,[1])
        c.settle(None,.8,.1)
        q = fresh()
        q.restore_internal(c.dump_internal())
        self.assertEqual(c.experience,q.experience)
        bad = q.dump_internal()
        bad["fast"] = .1
        with self.assertRaises(ValueError):
            fresh().restore_internal(bad)

    def test_budget(self):
        c = fresh()
        for i in range(64):
            c.choose(i//8,[i%8])
            c.settle(i%8,0.,0.)
        self.assertLessEqual(c.memory.peak,200)
        with self.assertRaises(ValueError):
            fresh(limit=100)

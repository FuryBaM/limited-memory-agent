import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v68_notebook import ROOT, notebook
from diagnose_v67 import fresh as previous
from diagnose_v68 import fresh, run, CASES
from mara.dialogue65 import GAMMA
from mara.tensor_backend import LIB
from mara.dialogue68 import Core68, entropy, loss, probability, DEPTH, INPUTS


def trained(**kw):
    c = fresh(**kw)
    for a in (0,1):
        c.choose(0,[a])
        c.settle(a+1,0.,0.)
        c.choose(a+1,[0])
        c.settle(None,float(a),float(1-a))
    return c


def full(c):
    with patch("mara.dialogue68.probability",return_value=1.):
        return c.choose(0,[0,1])


class MathTests(TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(entropy([(0.,0.)]*3),1.)
        self.assertLess(entropy([(1.,0.),(0.,1.)]),1.)

    def test_probability(self):
        self.assertEqual(probability([0.],[1.],.04),.5)
        self.assertLess(probability([-.01],[1.],.04),.5)
        self.assertGreater(probability([.01],[1.],.04),.5)

    def test_notebook(self):
        p = ROOT/"kaggle_v68.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")


@skipUnless(LIB.is_file(),"build libmara first")
class PassTests(TestCase):
    def test_delayed_actual_only(self):
        c = trained()
        start = deepcopy(c.margins)
        d = full(c)
        self.assertEqual(d.depth,DEPTH)
        c.settle(d.action+1,0.,0.)
        c.choose(d.action+1,[0])
        self.assertEqual(start,c.margins)
        cost = c.price
        c.price = .1
        c.settle(None,float(d.action),float(1-d.action))
        self.assertEqual(len(c.feedback),DEPTH)
        self.assertAlmostEqual(c.feedback[0]["reward"],GAMMA**2/2-2*cost)
        self.assertGreater(c.margins[0][0],0.)
        self.assertLess(c.margins[1][0],0.)
        self.assertAlmostEqual(sum(x["cost"] for x in c.feedback),d.cost)
        self.assertAlmostEqual(sum(x["reward"] for x in c.feedback),GAMMA**2/2-d.cost)
        with self.assertRaises(RuntimeError):
            c.settle(None,1.,0.)

    def test_incorrect_forecast(self):
        c = trained()
        d = full(c)
        c.settle(d.action+1,0.,0.)
        c.choose(d.action+1,[0])
        c.settle(None,0.,0.)
        self.assertLess(c.margins[0][0],0.)
        self.assertLess(c.feedback[0]["entropy_drop"],1.)

    def test_cost_of_partial_pass(self):
        c = trained()
        c.field.energy = 3*c.price
        d = full(c)
        self.assertEqual((d.depth,d.work),(1,3))
        c.settle(None,.5,.5)
        self.assertEqual(len(c.feedback),1)
        self.assertAlmostEqual(d.cost-c.feedback[0]["cost"],c.price)
        self.assertFalse(any(c.margins[1]))

    def test_zero_energy(self):
        c = trained()
        c.field.energy = 0.
        d = full(c)
        self.assertEqual(d.work,0)
        c.settle(None,1.,0.)
        self.assertFalse(c.feedback)

    def test_intervening_choice_censors_credit(self):
        c = trained()
        full(c)
        c.settle(0,0.,0.)
        before = deepcopy(c.margins)
        full(c)
        self.assertEqual(c.margins,before)
        self.assertFalse(c.feedback)

    def test_frozen(self):
        for c in (trained(learn_depth=False),trained()):
            c.field.frozen = c.learn_depth
            before = deepcopy(c.margins)
            full(c)
            c.settle(None,0.,1.)
            self.assertEqual(c.margins,before)
            self.assertTrue(c.feedback)

    def test_resume(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                p = Path(td)/("state."+ext)
                c = trained()
                full(c)
                c.settle(None,.8,.2)
                c.save(p)
                q = Core68.load(p,backend="py")
                self.assertEqual(c.margins,q.margins)
                self.assertEqual(c.memory.used,q.memory.used)
                self.assertEqual(c.choose(0,[0,1]),q.choose(0,[0,1]))
                c.save(p)
                with self.assertRaises(RuntimeError):
                    Core68.load(p,backend="py").settle(None,1.,0.)

    def test_migration_and_validation(self):
        c = previous()
        c.choose(1,[1])
        c.settle(None,1.,0.)
        q = fresh()
        q.restore_internal(c.dump_internal())
        self.assertEqual(c.experience,q.experience)
        self.assertEqual(q.margins,[[0.]*len(INPUTS)]*DEPTH)
        data = q.dump_internal()
        data["margins"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            fresh().restore_internal(data)

    def test_budget(self):
        c = fresh()
        for i in range(64):
            c.choose(i//8,[i%8])
            c.settle(i%8,0.,0.)
        self.assertLessEqual(c.memory.peak,200)
        with self.assertRaises(ValueError):
            fresh(limit=100)

    def test_replay_and_accounting(self):
        args = ("plastic",0,CASES["both"])
        a = run(*args)
        self.assertEqual(a,run(*args))
        for _,r in a[1]:
            self.assertAlmostEqual(r["net_improvement"],r["initial"]-r["loss"]-r["cost"])

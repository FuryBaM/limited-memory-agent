import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v89_notebook import ROOT, notebook
from diagnose_v89 import evaluate, fresh, scenes, stress
from mara.dialogue88 import Core88
from mara.dialogue89 import Reserve, Core89, improvement
from mara.tensor_backend import LIB


class Supply89(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v89.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")
        with self.assertRaises(ValueError):
            evaluate([1],[1])

    def test_recovery(self):
        rows = stress()
        self.assertGreater(rows[0]["pulse"],rows[29]["pulse"])
        self.assertGreater(rows[90]["pulse"],rows[29]["pulse"])
        a,b = Reserve(.1),Reserve(.1)
        a.recover(10,.8)
        b.recover(10,.2)
        self.assertGreater(a.level,b.level)
        for _ in range(1000):
            b.release(-1.)
            self.assertTrue(0<=b.level<=1)

    def test_validation(self):
        for v in (True,None,-.1,1.1,float("nan")):
            with self.assertRaises(ValueError):
                Reserve(v)

    def test_bonus(self):
        self.assertEqual(improvement(.9,0.),0.)
        self.assertEqual(improvement(.5,1.),0.)
        self.assertGreater(improvement(.9,1.),improvement(.6,1.))


@skipUnless(LIB.is_file(),"build libmara first")
class Feedback89(TestCase):
    def case(self,mode="verified"):
        c = fresh(0,mode)
        lines,qs = next(scenes(0))
        for line in lines:
            c.hear(line)
            c.advance(5)
        c.hear(qs[1][1])
        return c

    def test_only_self_rewards_without_outcome(self):
        for mode in ("reserve","self","verified"):
            c = self.case(mode)
            self.assertEqual(any(c.echo_policy.weights),mode=="self")
            self.assertEqual(c.reserve.level<1.,mode=="self")
            self.assertLessEqual(c.memory.peak,200)

    def test_validated_once(self):
        c = self.case()
        tok = c.action_token("A")
        with self.assertRaises(ValueError):
            c.outcome("B",tok,1.,0.)
        self.assertEqual(c.reserve.level,1.)
        c.outcome("A",tok,1.,0.)
        self.assertGreater(c.last_modulation["intrinsic"],0.)
        level = c.reserve.level
        with self.assertRaises(ValueError):
            c.outcome("A",tok,1.,0.)
        self.assertEqual(c.reserve.level,level)
        c.advance(5)
        self.assertGreater(c.reserve.level,level)

    def test_refuted(self):
        c = self.case()
        c.outcome("A",c.action_token("A"),0.,1.)
        self.assertEqual(c.last_modulation["intrinsic"],0.)
        self.assertLess(c.last_modulation["signal"],0.)

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for c in (self.case("self"),Core88(backend="py")):
                for ext in ("json","safetensors"):
                    path = Path(td)/("state."+ext)
                    c.save(path)
                    d = Core89.load(path,backend="py")
                    self.assertIsNone(d._eligibility)
                    self.assertEqual(d.mode89,getattr(c,"mode89","verified"))
                    self.assertEqual(d.reserve.level,getattr(c,"reserve",Reserve()).level)

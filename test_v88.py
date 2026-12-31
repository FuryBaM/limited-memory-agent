import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v88_notebook import ROOT, notebook
from diagnose_v88 import evaluate, fresh, scenes
from mara.contracts import ObservationInput
from mara.dialogue87 import Core87, Policy, SAY, THINK, SIZE
from mara.dialogue88 import Core88, DopaminePolicy, ETA, BOUND
from mara.homeostasis import Homeostasis
from mara.tensor_backend import LIB


class Modulation88(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v88.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")
        with self.assertRaises(ValueError):
            evaluate([1],[1])

    def test_local_and_delayed(self):
        p = DopaminePolicy()
        trace = [(THINK,((3,1.),),0.),(SAY,((0,.25),(1,.75)),.1)]
        self.assertAlmostEqual(p.modulate(trace,.1),ETA*.1*1.85)
        self.assertAlmostEqual(p.weights[SIZE+3],ETA*.1*.85)
        self.assertAlmostEqual(p.weights[0],ETA*.1*.25)
        self.assertEqual(sum(map(bool,p.weights)),3)
        self.assertEqual(p.modulate(trace,0.),0.)
        for _ in range(100):
            p.modulate(trace,-1.)
        self.assertEqual(min(p.weights),-BOUND)
        self.assertEqual(p.modulate(trace,-1.),0.)

    def test_expected_and_saturated(self):
        h = Homeostasis(dopamine=.8)
        self.assertEqual(h.outcome(1.,0.,1.,0.),0.)
        self.assertGreater(h.dopamine,0.)
        self.assertGreater(h.outcome(1.,0.,0.,0.),0.)
        h.dopamine = 1.
        self.assertAlmostEqual(h.outcome(1.,0.,0.,1.),.4)

    def test_validation(self):
        for v in (float("nan"),True,BOUND+.01,-BOUND-.01):
            with self.assertRaises(ValueError):
                DopaminePolicy(weights=[v]*(3*SIZE))
        with self.assertRaises(ValueError):
            DopaminePolicy(weights=[])


@skipUnless(LIB.is_file(),"build libmara first")
class Feedback88(TestCase):
    def case(self,cls=Core88):
        c = cls(seed=0,backend="py",precision="int4_sr")
        lines,qs = next(scenes(0))
        for line in lines:
            c.hear(line)
            c.advance(5)
        return c,qs[1][1]

    def test_feedback(self):
        for enabled,benefit in ((True,1.),(True,0.),(False,0.)):
            c,q = self.case()
            c.dopamine_enabled = enabled
            c.hear(q)
            token = c.action_token("A")
            self.assertFalse(any(c.echo_policy.weights))
            with self.assertRaises(ValueError):
                c.outcome("B",token,1.,0.)
            with patch.object(Policy,"settle",side_effect=AssertionError):
                c.outcome("A",token,benefit,1.-benefit)
            m = c.last_modulation
            self.assertGreater(m["pulse"]*(2*benefit-1),0.)
            self.assertEqual(m["dw"]>0,enabled)
            self.assertAlmostEqual(sum(c.echo_policy.weights),ETA*m["signal"])
            self.assertLessEqual(c.memory.peak,200)
            with self.assertRaises(ValueError):
                c.outcome("A",token,1.,0.)

    def test_expectation_from_passive_experience(self):
        c,q = self.case()
        for _ in range(4):
            c.process(ObservationInput("A",channel="passive",benefit=1.,harm=0.))
        self.assertFalse(any(c.echo_policy.weights))
        c.hear(q)
        c.outcome("A",c.action_token("A"),1.,0.)
        m = c.last_modulation
        self.assertAlmostEqual(m["pulse"],.2*.76**4)
        self.assertGreater(m["dopamine"],m["pulse"])
        self.assertAlmostEqual(m["dw"],ETA*m["pulse"])

    def test_frozen(self):
        c,q = self.case()
        c.hear(q)
        c.field.frozen = True
        c.outcome("A",c.action_token("A"),1.,0.)
        self.assertFalse(any(c.echo_policy.weights))
        self.assertIsNone(c._eligibility)

    def test_silence(self):
        c,q = self.case()
        c.echo_policy.weights[:2*SIZE] = [-BOUND]*(2*SIZE)
        c.chemistry.dopamine = .9
        with patch.object(c.echo_policy,"modulate",side_effect=AssertionError):
            self.assertFalse(c.hear(q).allowed)
        self.assertIsNone(c.action_token("A"))
        self.assertIsNone(c._eligibility)

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for cls in (Core87,Core88):
                c,q = self.case(cls)
                if cls is Core87:
                    c.echo_policy.rows[0] = [1.,.2,.6,.1]
                else:
                    c.echo_policy.weights[0] = -.5
                c.hear(q)
                token = c.action_token("A")
                for ext in ("json","safetensors"):
                    path = Path(td)/("state."+ext)
                    c.save(path)
                    d = Core88.load(path,backend="py")
                    self.assertIsNone(d._eligibility)
                    self.assertEqual(d.echo_policy.dump(),c.echo_policy.dump())
                    self.assertEqual(d.echo_policy.weights[0],-.5 if cls is Core88 else 0.)
                    with self.assertRaises(ValueError):
                        d.outcome("A",token,1.,0.)

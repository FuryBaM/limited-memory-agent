import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v87_notebook import ROOT, notebook
from diagnose_v87 import fresh, scenes, evaluate
from mara.dialogue86 import Core86, LIMIT
from mara.dialogue87 import Core87, Policy, SAY, THINK, WAIT, tiles
from mara.tensor_backend import LIB


class Decisions87(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v87.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_held_out(self):
        with self.assertRaises(ValueError):
            evaluate([1],[1])

    def test_delayed_credit(self):
        p = Policy()
        active = tiles((0.,.5,1.,0.))
        self.assertAlmostEqual(sum(w for i,w in active),1.)
        p.settle([(THINK,active,0.),(SAY,active,.1)],.9,.2,.3)
        for i,w in active:
            mass,b,h,cost = p.rows[THINK*len(p.rows)//3+i]
            self.assertAlmostEqual(mass,.85*w)
            self.assertAlmostEqual(b,.9*mass)
            self.assertAlmostEqual(h,.2*mass)
            self.assertAlmostEqual(cost,.3*mass)
            self.assertAlmostEqual(p.rows[i][3],.2*w)

    def test_effort_and_silence(self):
        p = Policy()
        a = tiles((0.,1.,0.,1.))
        for _ in range(10):
            p.settle([(SAY,a,0.)],1.,0.,.1)
            p.settle([(THINK,a,0.)],1.,0.,.4)
        self.assertGreater(p.value(SAY,a),p.value(THINK,a))
        for _ in range(30):
            for op in (SAY,THINK):
                p.settle([(op,a,0.)],0.,1.,.1)
        self.assertGreater(p.value(WAIT,a),max(p.value(THINK,a),p.value(SAY,a)))

    def test_validation(self):
        p = Policy()
        for row in ([0,1,0,0],[0,0,0,float("nan")],[0]*3,[-1,0,0,0]):
            data = p.dump()
            data[1] = row
            with self.assertRaises(ValueError):
                Policy.restore(data)


@skipUnless(LIB.is_file(),"build libmara first")
class Feedback87(TestCase):
    def case(self,seed=0,cls=Core87):
        c = cls(seed=seed,backend="py",precision="int4_sr")
        lines,questions = next(scenes(seed))
        for line in lines:
            c.hear(line)
            c.advance(5)
        _,q,expected = questions[1]
        return c,q,expected

    def test_learn_after_outcome(self):
        c,q,a = self.case()
        initial = c.echo_policy.dump()
        self.assertNotEqual(c.hear(q).text,a)
        token = c.action_token("A")
        with self.assertRaises(ValueError):
            c.outcome("B",token,1.,0.)
        self.assertEqual(c.echo_policy.dump(),initial)
        c.outcome("A",token,0.,1.)
        updated = c.echo_policy.dump()
        self.assertNotEqual(initial,updated)
        with self.assertRaises(ValueError):
            c.outcome("A",token,1.,0.)
        self.assertEqual(updated,c.echo_policy.dump())
        other,q,a = self.case(1)
        other.echo_policy = Policy.restore(updated)
        self.assertEqual(other.hear(q).text,a)
        self.assertGreater(other.loop_event["rounds"],0)
        self.assertLessEqual(other.loop_event["rounds"],LIMIT)
        self.assertEqual([step[0] for step in other._eligibility[1]],[THINK,SAY])
        self.assertLessEqual(other.loop_event["cost"],other.metabolism.last.search_cost)
        other.outcome("A",other.action_token("A"),1.,0.)
        self.assertTrue(any(row[1]>0 for row in other.echo_policy.rows))
        self.assertLessEqual(other.memory.peak,200)

    def test_wait_and_lock(self):
        c,q,_ = self.case()
        for row in c.echo_policy.rows[:2*len(c.echo_policy.rows)//3]:
            row[:] = [10.,0.,10.,0.]
        with patch.object(c.motor,"render",side_effect=AssertionError),patch.object(
                c.motor,"plan",side_effect=AssertionError):
            self.assertFalse(c.hear(q).allowed)
            self.assertEqual(c.loop_event["choice"],"wait")
            self.assertIsNone(c.action_token("A"))
            self.assertIsNone(c._eligibility)
            c.memory.speakers["A"].locked = True
            self.assertFalse(c.hear(q).allowed)
            self.assertIsNone(c.loop_event)

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for cls in (Core86,Core87):
                c,q,_ = self.case(cls=cls)
                if cls is Core87:
                    c.echo_policy.rows[0] = [1.,.2,.6,.1]
                c.hear(q)
                token = c.action_token("A")
                for ext in ("json","safetensors"):
                    path = Path(td)/("state."+ext)
                    c.save(path)
                    d = Core87.load(path,backend="py")
                    self.assertIsNone(d._eligibility)
                    self.assertEqual(d.echo_policy.rows,getattr(c,"echo_policy",Policy()).rows)
                    with self.assertRaises(ValueError):
                        d.outcome("A",token,1.,0.)

    def test_superseded(self):
        c,q,_ = self.case()
        c.hear(q)
        token = c.action_token("A")
        c.new_session("A")
        self.assertIsNone(c._eligibility)
        with self.assertRaises(ValueError):
            c.outcome("A",token,1.,0.)

    def test_gap_uses_learned_connections(self):
        c,q,_ = self.case()
        _,questions = next(scenes(0))
        direct = questions[0][1]
        longer = questions[-1][1]
        old = c.areas.dump()
        self.assertAlmostEqual(c.unresolved(direct),c.unresolved(longer))
        self.assertGreater(c.unresolved(q),c.unresolved(direct))
        self.assertEqual(old,c.areas.dump())
        self.assertEqual(fresh().unresolved(q),0.)

    def test_frozen_does_not_update(self):
        c,q,_ = self.case()
        c.hear(q)
        token = c.action_token("A")
        original = c.echo_policy.dump()
        c.field.frozen = True
        c.outcome("A",token,1.,0.)
        self.assertEqual(c.echo_policy.dump(),original)
        self.assertIsNone(c._eligibility)

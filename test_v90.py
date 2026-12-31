import json
from unittest import TestCase, skipUnless

from build_v90_notebook import ROOT, notebook
from diagnose_v90 import Initiative, ROLES, session, summarize, aggregate, evaluate
from mara.tensor_backend import LIB


class Audience90(TestCase):
    def test_receipt_and_locality(self):
        a = Initiative("ABCD",42)
        sid,token = a.choose(.6,3)
        self.assertIsNotNone(sid)
        with self.assertRaises(ValueError):
            a.choose(.6,3)
        for wrong in (("Z",token,1.),(sid,token+1,0.),(sid,token,float("nan"))):
            with self.assertRaises(ValueError):
                a.settle(*wrong)
        self.assertGreater(a.settle(sid,token,1.),0)
        for k,w in a.weights.items():
            self.assertEqual(w==(.5,.5),k!=sid)
        with self.assertRaises(ValueError):
            a.settle(sid,token,0.)

    def test_negative_error(self):
        a = Initiative("ABCD",42)
        sid,tok = a.choose(.2,4)
        self.assertLess(a.settle(sid,tok,0.),0.)
        self.assertLess(a.weights[sid][0],a.weights[sid][1])
        self.assertLess(a.reserve.level,1.)

    def test_no_content_or_energy(self):
        a = Initiative("ABCD",42)
        self.assertEqual(a.choose(.9,0),(None,None))
        a.energy = 0.
        self.assertEqual(a.choose(.9,1),(None,None))
        self.assertIsNone(a.pending)

    def test_frozen(self):
        a = Initiative("ABCD",42,plastic=False)
        for i in range(100):
            a.advance()
            sid,tok = a.choose(.7,4)
            if sid:
                a.settle(sid,tok,float(i%2))
        self.assertEqual(set(a.weights.values()),{(.5,.5)})

    def test_reproducible_and_remapped(self):
        pool = [dict(support=.6,word="а",related=True,useful=False)]
        events = session(42,pool,"social",200)
        self.assertEqual(events,session(42,pool,"social",200))
        first,second = [{e["sid"]:e["role"] for e in phase if e["sid"]}
                        for phase in (events[:200],events[200:])]
        self.assertEqual(set(first.values()),set(ROLES))
        self.assertTrue(all(second[k]!=v for k,v in first.items()))
        a = aggregate([summarize(events)])
        self.assertAlmostEqual(a["silent"]+sum(a[k]["share"] for k in ROLES),1.)
        self.assertIsNone(a["always"]["ignored"]["rate"])

    def test_names_are_opaque(self):
        a,b = Initiative("ABCD",12),Initiative("XYZQ",12)
        for i in range(80):
            a.advance()
            b.advance()
            x,t = a.choose(.8,5)
            y,u = b.choose(.8,5)
            self.assertEqual(t,u)
            if x:
                self.assertEqual("ABCD".index(x),"XYZQ".index(y))
                a.settle(x,t,float(i%2))
                b.settle(y,u,float(i%2))

    def test_notebook(self):
        path = ROOT/"kaggle_v90.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    @skipUnless(LIB.is_file(),"build libmara first")
    def test_experiment(self):
        result = evaluate([0,1],length=20)
        self.assertEqual(len(result["pool"]),10)
        self.assertEqual(result["summary"]["social"]["before"]["slots"],20)

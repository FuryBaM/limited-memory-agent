import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v72_notebook import ROOT, notebook
from diagnose_v72 import STEPS, diversity, evaluate, available, stimuli, fresh
from mara.dialogue64 import Chunks64, entropy_words
from mara.dialogue71 import Core71
from mara.dialogue72 import Chunks72, Core72
from mara.tensor_backend import LIB


class Metrics(TestCase):
    def test_notebook(self):
        p = ROOT/"kaggle_v72.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")

    def test_diversity(self):
        self.assertAlmostEqual(diversity(list(range(8)))["entropy"],1)
        self.assertEqual(diversity([0]*8)["gini"],.875)
        self.assertIsNone(diversity([1]*8)["lag1"])
        self.assertEqual(diversity([0,1,0,1]),diversity([7,3,7,3]))
        self.assertLess(diversity([0,1,0,1])["lag1"],0)

    def test_fallback(self):
        with patch("mara.dialogue64.native64") as lib, patch("os.urandom",return_value=b"a"*8):
            lib.return_value.mara_entropy64.return_value = 1
            self.assertEqual(entropy_words(2),(bytes(8)+b"a"*8,1))


@skipUnless(LIB.is_file(),"build libmara first")
class Native(TestCase):
    def test_previous_rounding(self):
        for regime in ("off","fatigue"):
            a,b = Chunks64(regime=regime),Chunks72(regime=regime)
            for x in stimuli(0)[0]:
                self.assertEqual(a.respond(x,True),b.observe_vector(x,[0]*8))
            self.assertEqual(a.state(),b.state())

    def test_simd(self):
        states = []
        for sr in (False,True):
            runs = []
            for simd in available():
                b = Chunks72(simd=simd,stochastic=sr)
                rng = b.control.rng
                for x in stimuli(0)[0]:
                    b.observe_vector(x,x[:8])
                self.assertEqual(rng!=b.control.rng,sr)
                runs.append(b.weights.raw)
            self.assertEqual(len(set(runs)),1)
            states.append(runs[0])
        self.assertNotEqual(*states)

    def test_drive(self):
        b = Chunks72()
        x = stimuli(0)[0][0]
        old = b.state()
        k = b.respond(x,isolated=True)[0]
        for bad in ([0]*7,[float("nan")]*8,[2]*8):
            with self.assertRaises(ValueError):
                b.observe_vector(x,bad)
        self.assertEqual(b.state(),old)
        target = (k+1)%8
        self.assertEqual(b.observe_vector(x,[1 if i==target else -1 for i in range(8)])[0],target)
        self.assertIsNone(b.drive)

    def test_replay(self):
        with patch("diagnose_v72.entropy_words",return_value=(bytes(8*STEPS),0)):
            r = evaluate([1])
        t = evaluate([1],r["tapes"])
        self.assertEqual(r["checks"],1)
        self.assertEqual(len(r["groups"]),24)
        for key,v in r["groups"].items():
            self.assertLessEqual(v["peak"],200)
            for k,x in v["avg"].items():
                if not k.endswith("_ms"):
                    self.assertEqual(x,t["groups"][key]["avg"][k])
        self.assertLess(r["effects"]["attention"]["wait"]["mean"],0)
        self.assertEqual(r["effects"]["rounding"]["wait"]["mean"],0)
        r["tapes"]["1"]["raw"] = "00"
        with self.assertRaises(ValueError):
            evaluate([1],r["tapes"])

    def test_snapshot(self):
        with TemporaryDirectory() as folder:
            for c in (fresh(stochastic=False),Core71(backend="py")):
                c.hear("старт")
                for ext in ("json","safetensors"):
                    p = Path(folder)/("memory."+ext)
                    c.save(p)
                    b = Core72.load(p,backend="py")
                    self.assertEqual(b.bank("A").state(),c.bank("A").state())
                    self.assertEqual(b.bank("A").stochastic,type(c)==Core71)
                    self.assertEqual(b.regime,c.regime)

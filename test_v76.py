import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v76_notebook import ROOT, notebook
from diagnose_v76 import corpus, fresh, trial
from mara.dialogue75 import Core75
from mara.dialogue76 import Core76
from mara.language76 import Language, CAP, BYTES, PARAMETERS
from mara.tensor_backend import LIB


class Contract(TestCase):
    def test_notebook(self):
        p = ROOT/"kaggle_v76.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")

    def test_invalid(self):
        d = Language().dump()
        for change in (dict(alphabet="11"),dict(packed="11"),dict(alphabet="\udfff"),
                       dict(packed=" "*100000),dict(extra=2)):
            with self.assertRaises(ValueError):
                Language.restore({**d,**change})

    def test_splits(self):
        for i in range(10):
            data = corpus(i)
            seen = {x+y for x,y in data["seen"]}
            for split in ("held","blind","novel"):
                self.assertFalse(seen.intersection(x+y for x,y in data[split]))
            self.assertEqual([x+y for x,y in data["held"]],[x+y for x,y in data["blind"]])


@skipUnless(LIB.is_file(),"build libmara first")
class CharacterTests(TestCase):
    def test_capacity_and_sparsity(self):
        l = Language()
        self.assertEqual(l.alphabet,"")
        self.assertEqual(PARAMETERS,100000)
        self.assertEqual(len(bytes(l.weights)),BYTES)
        self.assertEqual(l.complete(""),("",0.))
        l.learn("я")
        self.assertGreater(l.nonzero(),0)
        self.assertLessEqual(l.nonzero(),3*2*3)
        self.assertEqual(len(bytes(l.weights)),50000)

    def test_online(self):
        l = Language()
        self.assertEqual(l.learn("А").hits,0)
        l.learn("Туча над рекой.")
        before = l.dump()
        self.assertEqual(l.complete("Туча над")[0]," рекой.")
        self.assertGreater(l.score(" рекой.","Туча над").accuracy,.9)
        self.assertTrue(math.isfinite(l.score("🦔").bits))
        self.assertEqual(l.score("🦔").hits,0)
        self.assertEqual(before,l.dump())

    def test_saturation_and_relearning(self):
        l = Language()
        for _ in range(100):
            l.learn("Это кот.")
        self.assertEqual(l.complete("Это ")[0],"кот.")
        for _ in range(100):
            l.learn("Это пёс.")
        self.assertEqual(l.complete("Это ")[0],"пёс.")

    def test_unicode_limit(self):
        l = Language()
        text = "".join(chr(i+512) for i in range(220))
        l.learn(text)
        self.assertEqual(l.alphabet,text[:CAP])
        self.assertLessEqual(len(l.complete("",5)[0]),5)
        for n in (-1,0,257,True):
            with self.assertRaises(ValueError):
                l.complete("т",n)
        with self.assertRaises(ValueError):
            l.learn("x"*65536)

    def test_transfer_and_control(self):
        run = trial(2)
        shuffled = trial(2,True)
        self.assertEqual(run["curve"][0]["seen"]["exact"],0)
        self.assertGreater(run["curve"][-1]["held"]["exact"],.8)
        self.assertLess(shuffled["curve"][-1]["held"]["exact"],.2)
        self.assertEqual(run,trial(2))

    def test_speech(self):
        c = fresh()
        for _ in range(3):
            c.hear("Тебя зовут Мара.")
        a = c.hear("Тебя зовут")
        self.assertEqual((a.source,a.text),("characters76","Мара."))
        self.assertTrue(a.allowed)
        self.assertLessEqual(c.memory.peak,200)

    def test_only_input_trains(self):
        c = fresh()
        l = Language()
        for text in ("Мир вокруг.","Мир"):
            c.hear(text)
            l.learn(text)
        self.assertEqual(l.dump(),c.language.dump())
        c.advance(3.)
        self.assertEqual(l.dump(),c.language.dump())

    def test_isolation_and_lock(self):
        c = fresh()
        c.hear("Мой дом у моря.")
        old = c.language.dump()
        with patch.object(c.language,"complete",side_effect=AssertionError):
            c.hear("Мой дом","B")
            c.memory.speakers["A"].locked = True
            self.assertFalse(c.hear("Мой дом").allowed)
        self.assertEqual(c.language.dump(),old)
        f = fresh(frozen=True)
        f.hear("Привет")
        self.assertEqual(f.language.nonzero(),0)

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                p = Path(td)/("state."+ext)
                c = fresh(language_sid="B")
                c.hear("В саду растут розы.","B")
                c.save(p)
                a = Core76.load(p,backend="py")
                self.assertEqual(a.language_sid,"B")
                self.assertEqual(a.language.dump(),c.language.dump())
                self.assertEqual(a.language.complete("В саду растут")[0]," розы.")
                for obj in (a,c):
                    obj.hear("У окна цветы.","B")
                self.assertEqual(a.language.dump(),c.language.dump())
                v = Core75(backend="py")
                v.hear("Привет")
                v.save(p)
                a = Core76.load(p,backend="py")
                self.assertEqual(a.language.nonzero(),0)
                self.assertEqual(a.bank("A").state(),v.bank("A").state())

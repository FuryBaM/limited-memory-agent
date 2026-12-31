import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v82_notebook import ROOT, notebook
from diagnose_v78 import chain
from diagnose_v82 import fresh
from mara.areas82 import Areas, BANKS, PATHS, SIZE
from mara.dialogue81 import Core81
from mara.dialogue82 import Core82
from mara.language80 import LocalLanguage
from mara.tensor_backend import LIB


class Connections82(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v82.ipynb"
        doc = notebook()
        self.assertEqual(doc,json.loads(path.read_text(encoding="utf8")))
        self.assertLess(path.stat().st_size,1_000_000)
        for c in doc["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_reciprocal(self):
        a = Areas()
        lang = LocalLanguage()
        old = a.dump()
        self.assertEqual(a.connect(lang,"Первый второй третий",0.,.045),([],0.))
        self.assertEqual(a.dump(),old)
        for _ in range(20):
            a.connect(lang,"Первый второй третий",1.,.045)
        for name,link in a.links.items():
            self.assertEqual(max(row[-1] for row in link.dump()),15)
            for reverse in (True,False):
                signal = dict.fromkeys(link.cols if reverse else link.rows,1.)
                self.assertTrue(link.transmit(signal,reverse))
                self.assertFalse(link.transmit({i:1. for i in signal if i>=SIZE},reverse))
        data = a.dump()
        self.assertEqual(Areas.restore(data).dump(), data)
        data["links"]["wm"][0][-1] = 16
        with self.assertRaises(ValueError):
            Areas.restore(data)

    def test_no_self_learning(self):
        a = Areas()
        lang = LocalLanguage()
        pairs,_ = a.connect(lang,"Лена любит читать",1.,.045)
        old = a.dump()["links"]
        a.echo(pairs[-1][0])
        self.assertTrue(all(a.state.values()))
        self.assertEqual(a.source,"self")
        a.rest(30.,1.)
        self.assertFalse(any(a.state.values()))
        self.assertEqual(old,a.dump()["links"])


@skipUnless(LIB.is_file(), "build libmara first")
class Loop82(TestCase):
    def trained(self):
        c = fresh(0)
        lines, questions = chain(0)
        for line in lines:
            c.hear(line)
            c.advance(5)
        return c, questions[0]

    def test_no_access_to_forecast(self):
        with patch("mara.dialogue81.pattern",side_effect=AssertionError):
            c,(q,answer) = self.trained()
            propagate = c.language.propagate
            def substitute(*args):
                return "ложь",1.,propagate(*args)[2]
            with patch.object(c.language,"propagate",substitute), patch.object(
                    c.motor,"render",wraps=c.motor.render) as render:
                turn = c.hear(q)
            self.assertEqual(c.activity80["prediction"],"ложь")
            self.assertEqual((turn.text,turn.source),(answer,"broca82"))
            cue,limit = render.call_args.args
            self.assertEqual(len(cue),BANKS)
            self.assertTrue(all(type(i)==int and 1<=i<=BANKS*SIZE for i in cue))
            self.assertLessEqual(len(answer),limit)
            self.assertAlmostEqual(turn.action_cost,len(answer)*c.motor_event["unit"])
            self.assertLessEqual(c.memory.peak,200)

    def test_disconnection(self):
        c,(q,a) = self.trained()
        c.areas.disabled.update(PATHS)
        with patch.object(c.motor,"render",side_effect=AssertionError):
            self.assertFalse(c.hear(q).allowed)
            self.assertEqual(c.activity80["prediction"],a)
            c.advance(5)

    def test_private(self):
        c = fresh()
        c.hear("Лена любит читать.")
        old = c.areas.dump()
        with patch.object(c.motor,"render",side_effect=AssertionError):
            c.hear("Ещё одна фраза.","B")
            c.memory.speakers["A"].locked = True
            self.assertFalse(c.hear("Что любит Лена?").allowed)
        self.assertEqual(old,c.areas.dump())

    def test_snapshot(self):
        c,(q,a) = self.trained()
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                path = Path(td)/("test."+ext)
                c.save(path)
                other = Core82.load(path,backend="py")
                self.assertEqual(other.areas.dump(),c.areas.dump())
                self.assertEqual(other.hear(q).text,a)
                other.new_session("A")
                self.assertFalse(any(other.areas.state.values()))
                self.assertEqual(other.areas.source,"idle")
                old = Core81(backend="py")
                old.hear("Светит солнце.")
                old.save(path)
                restored = Core82.load(path,backend="py")
                self.assertEqual(restored.motor.alphabet,old.motor.alphabet)
                self.assertEqual(restored.areas.dump(),Areas().dump())

    def test_each_route_supports_literal_recall(self):
        for disabled in (("wm","mb"),("wb",)):
            c = fresh(disabled=disabled)
            c.hear("Лена любит читать.")
            c.advance(5)
            self.assertEqual(c.hear("Что любит Лена?").text,"читать")

    def test_same_context_different_experience(self):
        for verb in ("читать","ходить"):
            c = fresh()
            c.hear("Лена любит "+verb+".")
            c.advance(5)
            self.assertEqual(c.hear("Что любит Лена?").text,verb)
            before = c.areas.dump()["links"]
            weights = bytes(c.motor.weights)
            with patch.object(c.motor,"render",side_effect=AssertionError):
                c.advance(10)
            self.assertEqual(before,c.areas.dump()["links"])
            self.assertEqual(weights,bytes(c.motor.weights))

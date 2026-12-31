from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v86_notebook import ROOT, notebook
from diagnose_v86 import fresh, tasks
from mara.dialogue85 import Core85
from mara.dialogue86 import Core86, EchoField, LIMIT, QUANTUM
from mara.tensor_backend import LIB

QUESTION = "Кто хранит то, что выбирает Лена?"


class Contracts86(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v86.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_counterfactual(self):
        for seed in range(20):
            (_,first),(_,other),(_,missing),*_ = tasks(seed)
            self.assertEqual(first[-1][1],other[0][1])
            self.assertNotEqual(first[-1][2],other[0][2])
            self.assertIsNone(missing[0][2])


@skipUnless(LIB.is_file(),"build libmara first")
class Feedback86(TestCase):
    def trained(self,cls=Core86):
        c = fresh(0,cls)
        for text in ("Лена выбирает скрипку.","Рита хранит скрипку."):
            c.hear(text)
            c.advance(5)
        return c

    def contest(self,c):
        field = EchoField(c,"A",QUESTION)
        e = field.competition()
        field.activate(e)
        return e

    def test_return_before_speech(self):
        for path,expected in (("off","скрипку"),("pulse","скрипку"),
                              ("scrambled","скрипку"),("word","Рита")):
            c = self.trained()
            c.feedback_path = path
            with patch.object(c.motor,"render",wraps=c.motor.render) as render:
                turn = c.hear(QUESTION)
                self.assertEqual(turn.text,expected)
                render.assert_called_once()
            if path=="word":
                self.assertGreater(c.loop_event["selected"],0)
                self.assertGreater(c.loop_event["cost"],0.)
                self.assertLessEqual(c.loop_event["cost"],c.metabolism.last.search_cost)
                self.assertEqual(c.activity80["prediction"],"скрипку")
            self.assertLessEqual(c.memory.peak,200)

    def test_no_internal_writes(self):
        c = self.trained()
        e = self.contest(c)
        before = deepcopy(c.dump_internal())
        energy = c.energy
        flow = e.search_cost
        with patch.object(c.motor,"render",side_effect=AssertionError), patch.object(
                c.language,"learn",side_effect=AssertionError):
            c.rehearse(e)
        self.assertEqual(before,c.dump_internal())
        self.assertEqual(c.energy,energy)
        self.assertAlmostEqual(flow+c.loop_event["cost"],e.search_cost)
        self.assertLessEqual(e.search_cost,energy)
        self.assertEqual(e.language_input,QUESTION)

    def test_repetitions_and_budget(self):
        c = self.trained()
        e = self.contest(c)
        e.search_cost = c.energy
        with patch.object(c.motor,"plan",side_effect=AssertionError):
            c.rehearse(e)
        self.assertEqual(c.loop_event["cost"],0.)
        e = self.contest(c)
        with patch.object(c.motor,"plan",return_value="повтор"),patch.object(
                c.areas,"excite",return_value=(e.area_signal,.01)):
            c.rehearse(e)
        self.assertLessEqual(c.loop_event["rounds"],LIMIT)
        self.assertEqual(c.loop_event["distinct"],1)
        self.assertGreaterEqual(c.loop_event["cost"],QUANTUM*c.loop_event["rounds"])

    def test_exception_restores_activity(self):
        c = self.trained()
        e = self.contest(c)
        old = deepcopy(c.areas.dump())
        with patch.object(c.areas,"excite",side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                c.rehearse(e)
        self.assertEqual(old,c.areas.dump())

    def test_gate(self):
        c = self.trained()
        with patch.object(c.motor,"render",side_effect=AssertionError),patch.object(
                c.motor,"plan",side_effect=AssertionError):
            c.hear(QUESTION,"B")
            c.memory.speakers["A"].locked = True
            self.assertFalse(c.hear(QUESTION).allowed)
            self.assertIsNone(c.loop_event)

    def test_roundtrip(self):
        with TemporaryDirectory() as td:
            for cls in (Core85,Core86):
                c = self.trained(cls)
                for ext in ("json","safetensors"):
                    path = Path(td)/("test."+ext)
                    c.save(path)
                    other = Core86.load(path,backend="py")
                    self.assertIsNone(other.loop_event)
                    self.assertEqual(other.hear(QUESTION).text,"Рита")

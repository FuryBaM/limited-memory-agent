import ctypes as C
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v78_notebook import ROOT, notebook
from diagnose_v78 import fresh, probe
from mara.dialogue77 import Core77
from mara.dialogue78 import Core78
from mara.language78 import SpreadingLanguage, displacement, key
from mara.metabolism import MetabolicPlasticity
from mara.tensor_backend import LIB


class Contracts78(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v78.ipynb"
        doc = notebook()
        self.assertEqual(doc, json.loads(path.read_text(encoding="utf8")))
        self.assertLess(path.stat().st_size, 1_000_000)
        checkout = "".join(doc["cells"][1]["source"]).split('["checkout"')[1].split("cwd=folder")[0]
        for name in ("diagnose_v77.py", "diagnose_v78.py"):
            self.assertIn(name, checkout)
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")

    def test_silent_plasticity_and_cap(self):
        m = MetabolicPlasticity(True)
        self.assertEqual(m.observe("A", "silence", dw_field=1).plastic_burn, 0.)
        r = m.observe("A", "silence", dw_language=.5)
        self.assertAlmostEqual(r.plastic_burn, .5*m.config.delta_w_scale)
        self.assertAlmostEqual(r.total_cost, r.plastic_burn)
        self.assertEqual(m.observe("A", "engage", dw_language=100).plastic_burn, m.config.max_extra_cost)
        self.assertEqual(m.observe("A", "engage", dw_language=1, frozen=True).delta_w, 0.)

    def test_cycle(self):
        layer = SpreadingLanguage()
        layer.traces = {1:(1,1), 2:(3,1), 3:(6,1), 4:(4,1)}
        out = dict(layer._expand(1))
        self.assertEqual(set(out), {2,3,4})
        self.assertTrue(0 < out[4] < out[3] < out[2] < 1)
        layer.hops = 2
        self.assertNotIn(4, dict(layer._expand(1)))


@skipUnless(LIB.is_file(), "build libmara first")
class Transfer78(TestCase):
    def test_two_links(self):
        for reverse in (False, True):
            for r in probe(0, reverse=reverse)["results"]:
                self.assertEqual(r["by_depth"], ["", "", r["expected"], r["expected"]])
        for r in probe(0, broken=True)["results"]:
            self.assertFalse(r["by_depth"][-1])

    def test_unfamiliar_words(self):
        layer = SpreadingLanguage()
        for text in ("zaru tovi glip", "zaru pona clik", "biku tovi epan",
                     "biku rufa epan", "sake rufa almi", "sake vulo nori almi"):
            layer.learn(text)
        self.assertEqual(layer.recall("vulo nori zaru")[0], "glip")
        self.assertNotIn(key("vulo nori"), dict(layer._expand(key("vulo nori"))))

    def test_packed_delta(self):
        after = (C.c_uint8*3)(0xF0, 0x12, 0x00)
        self.assertAlmostEqual(displacement(bytes([0x0F,0x21,0]), after),
                               math.sqrt((225*2+2)/32)/15)
        self.assertEqual(displacement(bytes(after), after), 0.)
        with self.assertRaises(ValueError):
            displacement(b"", after)

    def test_one_bill_after_prediction(self):
        c = fresh()
        layer = SpreadingLanguage()
        for text in ("Один два три.", "Один два три.", "Три два один."):
            expected = layer.metered_learn(text)
            with patch.object(c.language, "recall", wraps=c.language.recall) as read:
                before = c.metabolism.cumulative_delta_w
                c.hear(text)
                read.assert_called_once()
            self.assertEqual(c.language_change, expected)
            self.assertEqual(c.language.dump(), layer.dump())
            self.assertEqual(c.language.extra(), layer.extra())
            r = c.metabolism.last
            self.assertAlmostEqual(r.dw_language, math.hypot(*expected))
            self.assertAlmostEqual(r.delta_w, r.dw_field+.45*r.dw_assoc+.5*r.dw_syn+r.dw_language)
            self.assertAlmostEqual(c.metabolism.cumulative_delta_w-before, r.delta_w)

    def test_isolation(self):
        c = fresh()
        c.hear("Мир вокруг.")
        old = c.language.extra()
        with patch.object(c.language, "metered_learn", side_effect=AssertionError):
            c.hear("Новый текст.", "B")
            self.assertEqual(c.metabolism.last.dw_language, 0.)
            c.memory.speakers["A"].locked = True
            c.hear("Новый текст.")
            c.advance(.5)
        self.assertEqual(c.language.extra(), old)
        f = fresh(frozen=True)
        f.hear("Мир вокруг.")
        self.assertEqual(f.language.nonzero(), 0)

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for ext in ("json", "safetensors"):
                path = Path(td)/("state."+ext)
                old = Core77(backend="py")
                old.hear("Один два три.")
                old.save(path)
                c = Core78.load(path, backend="py")
                self.assertEqual(c.language.extra(), old.language.extra())
                for i in range(12):
                    c.hear(f"x{i} y{i} z{i}")
                self.assertEqual(len(c.language.traces), 24)
                self.assertLessEqual(c.memory.peak, 200)
                c.save(path)
                other = Core78.load(path, backend="py")
                self.assertEqual(c.language.extra(), other.language.extra())
                self.assertEqual(c.language.dump(), other.language.dump())
                self.assertEqual(c.memory.context_slots, other.memory.context_slots)

    def test_dialogue_with_elapsed_time(self):
        c = fresh()
        for line in ("Барсик любит плавать.", "Барсик умеет читать.", "Реми любит нырять.",
                     "Реми нравится нырять.", "Тиму нравится бегать.", "Тиму по душе бегать."):
            c.hear(line)
            before = c.language.extra()
            c.advance(5)
            self.assertEqual(before, c.language.extra())
        question = "Что по душе Барсику?"
        self.assertNotEqual(c.language.recall(question, bridge=False)[0], "плавать")
        self.assertEqual(c.language.recall(question)[0], "плавать")
        self.assertEqual(c.hear(question).text, "плавать")

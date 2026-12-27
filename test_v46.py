import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from build_v46_notebook import ROOT, notebook
from diagnose_v45 import episodes
from diagnose_v46 import Core46, fresh, event
from mara.dialogue46 import LIVE, LINK, FadingField, fade
from mara.field import digest
from mara.semantic import Trace


class FadingTests(TestCase):
    def test_context_across_six_fillers(self):
        with patch("mara.dialogue45.advance", side_effect=AssertionError):
            samples = episodes(Core46, ["дом","лес","звук","лай","шум","пауза"], 145, 6)
        self.assertTrue(all(s["correct"] for s in samples[-4:]))
        self.assertTrue(all(s["source"] == "context46" for s in samples[-4:]))

    def test_activation_heat_and_surprise(self):
        def seed(error):
            c = fresh()
            f = FadingField(c, "A", "сигнал")
            f.histories(None)
            f.record(c.associative, (), "", error, .5)
            return event(c, "сигнал")
        high, low = seed(1.), seed(0.)
        self.assertGreater(high.activation, low.activation)
        hot = seed(0.)
        hot.heat = 15
        for _ in range(25):
            for r in (high, low, hot):
                fade(r)
        self.assertGreater(hot.activation, low.activation)
        self.assertGreater(high.activation, low.activation)

    def test_reactivation_idle_and_isolation(self):
        c = fresh()
        c.hear("дом")
        values = [event(c, "дом").activation]
        for _ in range(10):
            c.tick_idle()
            values.append(event(c, "дом").activation)
        self.assertTrue(all(a > b > 0 for a,b in zip(values,values[1:])))
        c.hear("дом")
        self.assertGreater(event(c, "дом").activation, values[-1])
        self.assertIsNone(event(c, "дом", "B"))
        c.new_session("A")
        self.assertEqual(event(c, "дом").activation, 0.)

    def test_credit_without_self_confirmation(self):
        c = fresh()
        for text in ["дом", "звук", "лай", "дом", "звук"]:
            c.hear(text)
        row = event(c, "дом")
        key = digest("звук", row.cue)
        answers = [r.value for r in c.associative.semantic.rows if r.role == LINK and r.cue == key]
        self.assertEqual(answers, ["лай"])
        self.assertTrue(any(r.role == LIVE and r.cue == "a"+digest("лай")
                            for r in c.associative.semantic.rows))
        prior = row.strength
        c.hear("лай")
        self.assertGreater(row.strength, prior)

    def test_cold_admission(self):
        layer = fresh().associative
        bank = layer.semantic
        for i in range(layer.capacity//2):
            bank.insert(Trace("A", LINK, str(i), "звук", .3, 0.), layer)
        for strength in (.1, .8):
            row = Trace("A", LINK, "новый", "звук", strength, 0.)
            bank.insert(row, layer, compete=True)
            self.assertEqual(row in bank.rows, strength > .3)
            self.assertEqual(len(bank.rows), layer.capacity//2)

    def test_pressure_and_restore(self):
        c = fresh()
        for i in range(26):
            c.hear(f"фрагмент {i}")
            self.assertLessEqual(len(c.associative), c.associative.capacity)
            self.assertLessEqual(len(c.associative.semantic.rows), c.associative.capacity//2)
        with TemporaryDirectory() as d:
            path = Path(d)/"state.json"
            c.save(path)
            clone = Core46.load(path, backend="py")
        self.assertEqual(clone.associative.semantic.dump(), c.associative.semantic.dump())
        self.assertEqual(c.hear("фрагмент 2"), clone.hear("фрагмент 2"))

    def test_frozen_read(self):
        core = fresh()
        core.hear("лес")
        core.associative.frozen = True
        before = core.associative.semantic.dump()
        core.hear("звук")
        self.assertEqual(before, core.associative.semantic.dump())

    def test_novel_distractions(self):
        c = fresh()
        for x, y in [("дом", "лай"), ("лес", "шум")]*3:
            for _ in range(6):
                c.tick_idle()
            for line in (x, "звук", y):
                c.hear(line)
        with TemporaryDirectory() as d:
            path = Path(d)/"trained.json"
            c.save(path)
            for x, y in [("дом", "лай"), ("лес", "шум")]:
                test = Core46.load(path, backend="py")
                for _ in range(6):
                    test.tick_idle()
                test.hear(x)
                for i in range(12):
                    test.hear(f"сигнал {i}")
                self.assertEqual(test.hear("звук").text, y)

    def test_notebook(self):
        self.assertEqual(json.loads((ROOT/"kaggle_v46.ipynb").read_text()), notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v46", "exec")

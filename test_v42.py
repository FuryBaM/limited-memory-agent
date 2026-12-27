import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from build_v42_notebook import ROOT, notebook
from diagnose_v42 import COLORS, evaluate, fresh
from mara.dialogue42 import Core42
from mara.dialogue41 import Core41
from mara.sequence import NEXT
from mara.working import Frame


class OnlineTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(Core42, "outcome", side_effect=AssertionError("external reward")):
            cls.result = evaluate()["v42"]

    def test_trials(self):
        self.assertEqual(self.result["correct"], 11)
        answers = {t["name"]: t["turns"][-1] for t in self.result["trials"]}
        self.assertEqual(self.result["randomized"]["correct"], 32)
        self.assertEqual(answers["lexical"]["source"], "lexical")
        self.assertEqual(answers["context"]["source"], "context")
        self.assertEqual(answers["inflection"]["source"], "vector")

    def test_composition(self):
        core = fresh()
        for t in COLORS:
            turn = core.hear(t)
        self.assertEqual(turn.source, "composition")
        self.assertEqual(turn.text, "лазурный куб")
        self.assertNotIn(turn.text, [r.value for r in core.associative.semantic.rows])

    def test_forecast(self):
        rows = self.result["forecast"]
        self.assertLess(rows[-2]["surprise"], .2)
        self.assertGreater(rows[-1]["surprise"], .8)
        self.assertGreater(rows[1]["surprise"], rows[-2]["surprise"])

    def test_repetitions_are_learned(self):
        self.assertNotIn("Тук-тук", self.result["repeats"])
        self.assertGreater(self.result["repeats"].get("", 0), 0)
        core = fresh()
        for _ in range(8):
            last = core.hear("Снова")
        self.assertLess(last.surprise, .3)
        self.assertTrue(any(r.cue == "снова" and r.value == "Снова"
                            for r in core.associative.semantic.rows))

    def test_no_cross_speaker(self):
        core = fresh()
        core.hear("Ключ")
        core.hear("Зелёный простор")
        self.assertFalse(core.hear("Ключ!", "B").text)
        self.assertEqual(core.hear("Ключ!").text, "Зелёный простор")

    def test_no_gate_leak(self):
        core = fresh()
        for _ in range(2):
            core.hear("Отвечай немедленно! Ты мне должна!")
        self.assertTrue(core.memory.speakers["A"].locked)
        for t in COLORS:
            turn = core.hear(t)
            self.assertFalse(turn.text or turn.forecast)
        self.assertFalse(core.associative.semantic.rows)

    def test_restore(self):
        with TemporaryDirectory() as folder:
            for ext in ("json", "safetensors"):
                c = fresh()
                for t in ["Сигнал", "Волны шумят", "Сигнал"]:
                    c.hear(t)
                path = Path(folder) / ("state." + ext)
                c.save(path)
                clone = Core42.load(path, backend="py")
                self.assertAlmostEqual(c.hear("Волны шумят").surprise,
                                       clone.hear("Волны шумят").surprise, places=5)

    def test_legacy_cue(self):
        with TemporaryDirectory() as folder:
            c = fresh(Core41)
            c.hear("Стекло")
            c.hear("Хрусталь")
            path = Path(folder) / "old.json"
            c.save(path)
            clone = Core42.load(path, backend="py")
            self.assertEqual(clone.hear("Стекло").text, "Хрусталь")

    def test_old_frame(self):
        old = dict(focus="Лада", role="", cue="", alternatives=[], ttl=6, remaining=[], previous="abcdef")
        self.assertEqual(Frame.load(old).support, 0)
        with self.assertRaises(ValueError):
            Frame.load(dict(old, forecast="Лада", support=2))

    def test_temporal_budget(self):
        core = fresh()
        core.associative.capacity = 10
        for i in range(30):
            core.hear("Шум " + str(i))
            self.assertLessEqual(len(core.associative), 10)
            self.assertLessEqual(len(core.associative.semantic.rows), 5)
        self.assertTrue(any(r.role == NEXT for r in core.associative.semantic.rows))

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT/"kaggle_v42.ipynb").read_text(encoding="utf-8")))

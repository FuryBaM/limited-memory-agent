import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from build_v45_notebook import ROOT, notebook
from diagnose_v45 import Core45, NoHistory, episodes, fresh
from mara.dialogue45 import advance, keys, CONTEXT
from mara.field import digest
from mara.sequence import NEXT
from mara.working import Frame


class EventTests(TestCase):
    def test_bypass_both_parsers(self):
        core = fresh()
        with patch("mara.dialogue41.understand", side_effect=AssertionError), \
             patch("mara.adapter.StructuralInputAdapter.extract", side_effect=AssertionError):
            self.assertFalse(core.hear("Как тебя зовут?").text)
            core.hear("Тебя зовут Мара.")
            self.assertEqual(core.hear("Как тебя зовут?").text, "Тебя зовут Мара.")
        self.assertTrue(all(r.role in (NEXT, CONTEXT) for r in core.associative.semantic.rows))

    def test_context(self):
        for words in (["дом", "лес", "звук", "лай", "шум", "пауза"],
                      ["мэв", "рэн", "шив", "фом", "люп", "дэр"]):
            def hits(cls):
                return sum(s["correct"] for s in episodes(cls, words, 712, 1) if s["run"] >= 2)
            self.assertEqual(hits(Core45), 6)
            self.assertLess(hits(NoHistory), 6)

    def test_action_separate_from_target(self):
        c = fresh()
        for line in ("свет", "звук", "свет"):
            turn = c.hear(line)
        self.assertEqual(turn.text, "звук")
        c.hear("ветер")
        frame = c.memory.working["A"]
        self.assertIn("1a"+digest("звук"), frame.history)
        self.assertIn("1x"+digest("свет"), frame.history)
        c.hear("тишина")
        key = dict(keys("ветер", ("1a"+digest("звук"),)))
        self.assertEqual([r.value for r in c.associative.semantic.rows
                          if r.role == CONTEXT and r.cue in key], ["тишина"])

    def test_fade_and_expiry(self):
        f = Frame(previous="знак")
        levels = []
        for _ in range(4):
            f = Frame(previous="знак", history=advance(f))
            levels.append(list(dict(keys("гул", f.history)).values()))
        self.assertEqual(levels[-1], [1., .55, .55**2])
        c = fresh()
        c.hear("гул")
        for _ in range(6):
            c.tick_idle()
        self.assertNotIn("A", c.memory.working)

    def test_memory_and_speaker(self):
        c = fresh()
        for s in ("дом", "звук", "лай", "лес", "звук", "шум", "дом"):
            c.hear(s)
        with TemporaryDirectory() as d:
            p = Path(d)/"memory.json"
            c.save(p)
            other = Core45.load(p, backend="py")
        self.assertEqual(c.memory.working, other.memory.working)
        self.assertEqual(c.hear("звук"), other.hear("звук"))
        self.assertFalse(other.hear("звук", "B").text)

    def test_bounded(self):
        core = fresh()
        for i in range(84):
            core.hear(f"звук {i}")
            self.assertLessEqual(len(core.associative.semantic.rows), core.associative.capacity//2)
            self.assertLessEqual(len(core.memory.working["A"].history), 6)
            core.memory.check()

    def test_notebook(self):
        self.assertEqual(json.loads((ROOT/"kaggle_v45.ipynb").read_text()), notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v45", "exec")

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from build_v44_notebook import notebook, ROOT
from diagnose_v44 import COLORS, Core44, corrections, fresh, permutations, randomized
from mara.dialogue44 import predict
from mara.semantic import Trace
from mara.sequence import NEXT, SequenceField


class LinkTests(TestCase):
    def test_transfer_without_substitution(self):
        with patch.object(SequenceField, "compose", side_effect=AssertionError):
            self.assertEqual(randomized(Core44)["correct"], 32)
            self.assertEqual(permutations(Core44)["correct"], 32)

    def test_competing_observations(self):
        rows = [Trace("A", NEXT, "звук", s, .7, .2) for s in ("гул", "звон")]
        self.assertFalse(list(predict(rows, "звук")))
        rows[1].heat = 8
        self.assertEqual(next(predict(rows, "звук"))[0], "звон")
        self.assertFalse(list(predict(rows, "море")))

    def test_no_revision_multiplier(self):
        plain = corrections("")
        self.assertEqual([r["answer"] for r in plain[:4]], ["Мара", "", "", "Алиса"])
        for prefix in ("Теперь ", "Нет, ", "Исправление "):
            for a,b in zip(plain, corrections(prefix)):
                self.assertEqual(a["answer"], b["answer"])
                for key in ("familiarity", "confidence"):
                    self.assertAlmostEqual(a[key], b[key], places=8)

    def test_prequential_error(self):
        def close(text):
            core = fresh()
            for line in COLORS:
                turn = core.hear(line)
            self.assertEqual((turn.text, turn.source), ("лазурный куб", "links"))
            return core.hear(text).measurements[0]
        hit, miss = close("лазурный куб"), close("тень ветра")
        self.assertEqual(hit.confidence, miss.confidence)
        self.assertLess(hit.surprise, miss.surprise)
        self.assertLess(hit.eta, miss.eta)

    def test_isolation_and_snapshot(self):
        core = fresh()
        for line in COLORS[:-1]:
            core.hear(line)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"core.json"
            core.save(path)
            restored = Core44.load(path, backend="py")
        self.assertFalse(restored.hear(COLORS[-1], "B").text)
        self.assertEqual(restored.hear(COLORS[-1]).text, "лазурный куб")

    def test_incomplete(self):
        core = fresh()
        for line in COLORS[:2]+COLORS[4:]:
            turn = core.hear(line)
        self.assertFalse(turn.text)

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT/"kaggle_v44.ipynb").read_text()))
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v44", "exec")

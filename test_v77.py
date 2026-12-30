import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v77_notebook import ROOT, notebook
from diagnose_v77 import chat_check, dialogue_trial, fresh, train
from mara.dialogue76 import Core76
from mara.dialogue77 import Core77
from mara.language76 import BYTES as LOCAL
from mara.language77 import AssociativeLanguage, BYTES, TOTAL, TRACES
from mara.tensor_backend import LIB


class Contract77(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v77.ipynb"
        self.assertLess(path.stat().st_size, 1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")), notebook())
        for c in notebook()["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), str(path), "exec")

    def test_storage(self):
        self.assertEqual(TOTAL, 1_000_000)
        self.assertEqual(BYTES+LOCAL, TOTAL//2)
        layer = AssociativeLanguage()
        data = layer.extra()
        for change in (dict(context="ab"), dict(traces=[[1, 2, 3]]*2),
                       dict(traces=[[1, 2**512, 1]]), dict(traces=[[1, 1, 0]]),
                       dict(traces=[[i+1, 1, 1] for i in range(TRACES+1)])):
            with self.assertRaises(ValueError):
                layer.restore_extra({**data, **change})
        self.assertEqual(data, layer.extra())


@skipUnless(LIB.is_file(), "build libmara first")
class Transfer77(TestCase):
    def test_experience(self):
        answers = []
        for opts in ({}, dict(swap=True), dict(reverse=True)):
            layer, items = train(0, **opts)
            old = layer.extra(), layer.dump()
            words = [layer.recall(q["transfer"])[0] for q in items]
            self.assertEqual(words, [q["action"] for q in items])
            self.assertLessEqual(len(layer.traces), TRACES)
            self.assertNotEqual(words, [layer.recall(q["transfer"], False)[0] for q in items])
            self.assertEqual(old, (layer.extra(), layer.dump()))
            answers.append(words)
        self.assertTrue(all(a != b == c for a, b, c in zip(*answers)))

    def test_speech(self):
        r = chat_check()
        self.assertFalse(r["history"][0]["prediction"])
        self.assertEqual((r["answer"], r["source"]), ("плавать", "associations77"))
        self.assertLessEqual(r["peak"], 200)

    def test_privacy(self):
        c = fresh()
        c.hear("Мир вокруг.")
        data = c.language.extra()
        with patch.object(c.language, "recall", side_effect=AssertionError):
            c.hear("Мир вокруг.", "B")
            c.memory.speakers["A"].locked = True
            self.assertFalse(c.hear("Мир вокруг.").allowed)
        self.assertEqual(data, c.language.extra())
        f = fresh(frozen=True)
        f.hear("Мир вокруг.")
        self.assertEqual(f.language.extra(), AssociativeLanguage().extra())

    def test_migration(self):
        with TemporaryDirectory() as td:
            for ext in ("json", "safetensors"):
                path = Path(td)/("state."+ext)
                old = Core76(backend="py")
                old.hear("Осенью дождь.")
                old.save(path)
                c = Core77.load(path, backend="py")
                self.assertEqual(old.language.dump(), c.language.dump())
                self.assertEqual(c.language.extra(), AssociativeLanguage().extra())
                c.hear("Летом жара.")
                c.save(path)
                other = Core77.load(path, backend="py")
                self.assertEqual(c.language.extra(), other.language.extra())
                self.assertEqual(c.language.dump(), other.language.dump())
                self.assertLessEqual(other.memory.peak, 200)

    def test_energy_control_is_separate(self):
        trial = dialogue_trial(0)
        self.assertGreater(trial["silent"], 0)
        for turn in trial["turns"]:
            self.assertLess(turn["energy"], 1.)
            self.assertEqual(turn["prediction"], turn["expected"])
            self.assertEqual(turn["charged"], turn["expected"])
            if not turn["allowed"]:
                self.assertFalse(turn["answer"])

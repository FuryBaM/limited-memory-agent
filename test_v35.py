import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from build_v34_1_notebook import ROOT, build
from diagnose_v35 import run
from mara import SocialCore
from mara.associative import AssociativeMemoryLayer
from mara.dialogue35 import fresh35, speak, think
from mara.meaning_ru import extract_meaning
from mara.semantic import Meaning, Recall


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.c = fresh35()

    def hear(self, text, sid="A"):
        return think(self.c, sid, text)[1]

    def test_two_hops_and_isolation(self):
        self.hear("Ира проживает в Курске. Аркадий живет в Минске.")
        self.hear("Ира хранит новый паспорт.")
        q = "Где живет хранитель нового паспорта?"
        self.assertEqual(self.hear(q).answer, "Курск")
        self.assertIsNone(self.hear(q, "B").answer)
        self.assertIsNone(self.hear("Кто хранит старый паспорт?").answer)

    def test_single_noun(self):
        self.hear("Катя хранит компас.")
        self.assertEqual(self.hear("Кто хранит компас?").answer, "Катя")
        self.hear("Теперь компас хранит Зоя.")
        self.assertEqual(self.hear("У кого компас?").answer, "Зоя")

    def test_competition_confirmation_revision(self):
        self.hear("Зелёный билет хранит Лев.")
        self.hear("Зелёный билет хранит Игорь.")
        q = "У кого зелёный билет?"
        self.assertIsNone(self.hear(q).answer)
        self.hear("Зелёный билет хранит Игорь.")
        self.assertEqual(self.hear(q).answer, "Игорь")
        self.hear("Теперь зелёный билет хранит Лев.")
        self.assertEqual(self.hear(q).answer, "Лев")

    def test_cognitive_replay(self):
        r = self.hear("Лев живет в Томске.")
        self.assertEqual(r.surprise, 1.)
        mem = self.c.associative.semantic
        before = mem.rows[0].strength
        self.assertEqual(mem.consolidate(), 1)
        self.assertGreater(mem.rows[0].strength, before)
        self.assertEqual(mem.consolidate(), 0)
        self.assertLess(self.hear("Лев живет в Томске.").surprise, .2)

    def test_never_writes_questions_or_negation(self):
        for text in ("Вера живет в Туле?", "Иван не живёт в Москве.", "Если Иван живёт в Москве"):
            self.assertFalse(extract_meaning(text).observations)

    def test_budget_and_restore(self):
        layer = AssociativeMemoryLayer(6)
        for n in range(30):
            vec = tuple(int(j == n) for j in range(32))
            layer.bind(vec, vec, .3, trust=.9, energy=.7)
            layer.semantic.learn("X", Meaning((("r", str(n), "value"),)), .9, layer)
            self.assertLessEqual(len(layer.traces) + len(layer.semantic.rows), 6)
        self.assertEqual(len(layer.semantic.rows), 3)
        self.assertEqual(layer.resized(10).semantic.dump(), layer.semantic.dump())
        bad = layer.dump()
        bad["semantic_v35"] *= 2
        with self.assertRaises(ValueError):
            layer.restore(bad)

    def test_checkpoints(self):
        self.hear("Римма живёт в Пскове.")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.json"
            self.c.save(path)
            c = SocialCore.load(path, backend="py")
            self.assertEqual(c.associative.semantic.dump(), self.c.associative.semantic.dump())
            weights = path.with_suffix(".safetensors")
            self.c.export_tensors(weights)
            loaded = SocialCore.import_tensors(weights, backend="py")
            self.assertEqual(loaded.associative.semantic.dump(), self.c.associative.semantic.dump())

    def test_silence(self):
        b = Mock()
        self.assertFalse(speak(self.c, "A", "?", b, Mock(allow_speech=False), Recall("Тула")))
        b.generate.assert_not_called()

    def test_frozen(self):
        c = SocialCore(frozen=True, backend="py")
        think(c, "X", "Лев живет в Томске.")
        self.assertFalse(c.associative.semantic.rows)

    def test_paired_worlds(self):
        report = run()
        for stage, counts in report["scores"].items():
            self.assertEqual((counts["direct"], counts["two_hop"]), (6, 6), stage)
        for world in report["worlds"]:
            self.assertGreater(world["turns"][-1]["energy"], world["turns"][-1]["energy_v34"])
            self.assertIsNone(world["stages"]["no_memory"][0]["answer"])

    def test_notebook(self):
        doc = json.loads((ROOT / "kaggle_v35.ipynb").read_text())
        self.assertEqual(doc, build(v35=True))
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")

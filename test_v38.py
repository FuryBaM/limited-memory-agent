import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from build_v38_notebook import notebook, ROOT
from diagnose_v38 import SCENARIOS, evaluate
from mara import SocialCore, ObservationInput
from mara.dialogue35 import fresh35
from mara.dialogue38 import chat38, project, render, process_fragment
from mara.fragments_ru import parse
from mara.semantic import Meaning, Recall
from mara.working import Frame, Fragment, TTL, prediction, resolve


class WorkingTests(TestCase):
    def setUp(self):
        self.c = fresh35()

    def say(self, text, sid="A"):
        return chat38(self.c, None, None, sid, text)

    def get(self, cue, role, sid="A"):
        return self.c.associative.semantic.recall(sid, cue, (role,)).answer

    def test_paired(self):
        data = evaluate()
        self.assertEqual(data["working"]["scores"]["correct"], len(SCENARIOS))
        self.assertEqual(data["disabled"]["scores"]["correct"], 0)

    def test_speaker_isolation(self):
        self.say("У меня есть собака.")
        self.say("Рекс.", "B")
        self.assertFalse(self.get("собака", "name", "B"))
        self.assertTrue(self.c.memory.working["A"].role)
        self.say("Барсик.")
        self.say("Он любит спать.", "B")
        self.assertEqual(self.get("собака", "name"), "Барсик")
        self.assertFalse(self.get("Барсик", "verb:любит", "B"))
        self.assertFalse(self.get("Барсик", "verb:любит"))

    def test_unrelated_single_word_and_topic(self):
        self.say("У меня есть кошка.")
        self.say("Спасибо.")
        self.say("Алиса.")
        self.assertFalse(self.get("кошка", "name"))
        self.say("Маша живёт в Омске.")
        self.say("На улице идёт дождь.")
        self.say("Она умеет танцевать.")
        self.assertFalse(self.get("Маша", "verb:умеет"))

    def test_age_and_session(self):
        self.say("У меня есть кошка.")
        for _ in range(TTL):
            self.c.tick_idle()
        self.assertNotIn("A", self.c.memory.working)
        self.say("У меня есть лошадь.")
        self.c.new_session("A")
        self.say("Снежка.")
        self.assertIsNone(self.get("лошадь", "name"))

    def test_conflict_rejects_third_name(self):
        self.say("Синий ключ хранит Вера.")
        self.say("Синий ключ хранит Лада.")
        self.say("Марта.")
        self.assertIsNone(self.get("син ключ", "holder"))
        self.assertFalse(any(r.value == "Марта" for r in self.c.associative.semantic.rows))

    def test_general_role_binding(self):
        frame = Frame(role="custom", cue="инструмент", alternatives=("Альфа", "Бета"))
        self.assertEqual(resolve(Fragment(short="бета"), frame),
                         Meaning((("custom", "инструмент", "Бета"),), revision=True))
        self.assertFalse(resolve(Fragment(short="гамма"), frame).observations)
        self.assertFalse(resolve(parse("Он читает сказки."), None).observations)
        self.assertEqual(resolve(parse("Он читает сказки."), Frame(focus="Павел")).observations,
                         (("verb:читает", "Павел", "сказки"),))

    def test_structured_turns(self):
        packet = ObservationInput("A", features=dict(surprise_band="low", contradiction="none",
                                                     repetition="mid", volatility="steady"))
        for fragment in (Fragment(introduction="помощник"), Fragment(short="Алла"),
                         Fragment(relative=("verb:ценит", "тишину")),
                         Fragment(Meaning(cue="помощник", roles=("name", "verb:ценит")))):
            result = process_fragment(self.c, packet, fragment)
        self.assertEqual(result[2].text, "Алла ценит тишину.")

    def test_prediction_and_consolidation(self):
        m = Meaning((("name", "кот", "Борис"),))
        mem = self.c.associative.semantic
        self.assertEqual(prediction(mem, "A", m), 1)
        self.say("У меня есть кот.")
        self.say("Борис.")
        e = prediction(mem, "A", m)
        self.assertLess(e, .3)
        self.assertEqual(self.c.consolidate_meanings(), 1)
        self.assertLess(prediction(mem, "A", m), e)

    def test_resume_unfinished_path(self):
        self.say("Нина живёт в Томске.")
        self.say("В каком городе живёт хранитель белого зонта?")
        self.assertEqual(self.c.memory.working["A"].remaining, ("city",))
        self.assertEqual(self.say("Нина.")[2].text, "Город, где живёт Нина, — Томск.")

    def test_pending_checkpoint(self):
        self.say("Синий ключ хранит Вера.")
        self.say("Синий ключ хранит Лада.")
        with TemporaryDirectory() as td:
            path = Path(td)/"state.safetensors"
            self.c.export_tensors(path)
            self.c = SocialCore.import_tensors(path, backend="py")
            self.assertIn("Лада", self.c.memory.working["A"].alternatives)
            self.say("Лада.")
            self.assertEqual(self.get("син ключ", "holder"), "Лада")

    def test_bounded(self):
        for i in range(110):
            self.say("У меня есть собака.", str(i))
            self.assertLessEqual(self.c.memory.used, 200)
            self.assertLessEqual(self.c.memory.peak, 200)
        self.assertGreater(len(self.c.memory.working), 1)
        with TemporaryDirectory() as td:
            path = Path(td)/"state.json"
            self.c.save(path)
            restored = SocialCore.load(path, backend="py")
            self.assertEqual(restored.memory.working, self.c.memory.working)

    def test_revocation(self):
        recall = Recall("рисовать", .99, (("verb:умеет", "Яна", (("рисовать", .99),)),))
        d = Mock(allow_speech=True, mode="ACT", intent="refuse")
        p = project(d, recall, self.c, None)
        self.assertFalse(p.answer or p.subject)
        d.allow_speech = False
        adapter = Mock()
        render(project(d, recall, self.c, None), adapter)
        adapter.generate.assert_not_called()

    def test_parser_has_no_fixture_nouns(self):
        self.assertEqual(parse("Что исследует мой дрон?").meaning.roles, ("name", "verb:исследует"))
        self.assertFalse(parse("Он не умеет читать.").relative)

    @skipUnless(importlib.util.find_spec("torch"), "optional native voice")
    def test_adapter_covers_every_role(self):
        from mara.voice38 import Voice38
        roles = [p.role for p in Voice38.training_plans(len(Voice38.roles), 38)]
        self.assertEqual(tuple(roles), Voice38.roles)

    def test_notebook(self):
        doc = json.loads((ROOT/"kaggle_v38.ipynb").read_text())
        self.assertEqual(doc, notebook())
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "V38", "exec")

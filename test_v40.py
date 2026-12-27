import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from build_v40_notebook import ROOT, notebook
from diagnose_v39 import DOG, PAIR
from diagnose_v40 import LESSON, evaluate
from mara import SocialCore
from mara.dialogue35 import fresh35
from mara.dialogue40 import chat40, express
from mara.experience import predict
from mara.semantic import Meaning, Recall


class ExperienceTests(TestCase):
    def setUp(self):
        self.core = fresh35()

    def say(self, text, sid="A", voice=None):
        return chat40(self.core, None, voice, sid, text)

    def test_paired(self):
        report = evaluate()
        scores = report["working"]["scores"]
        self.assertEqual(scores["correct"], scores["total"])
        self.assertEqual(scores["recalled"], 12)
        self.assertEqual(report["disabled"]["scores"]["recalled"], 0)
        self.assertTrue(all(row["passed"] for row in report["gate"]))

    def test_transfer_is_not_persisted_as_an_observation(self):
        for text in LESSON[:6]:
            self.say(text)
        rows = self.core.associative.semantic.rows
        self.assertEqual(len(rows), 3)
        inferred = self.say(LESSON[6])[1]
        self.assertEqual(inferred.answer, "Андрей")
        self.assertEqual(len(rows), 3)
        self.assertLess(inferred.confidence, self.say(LESSON[-1])[1].confidence)
        self.say("Теперь твоё имя Лада.")
        result = predict(self.core.associative.semantic, "A", "@source", "exp:имя")
        self.assertIsNone(result.answer)

    def test_speaker_and_open_question_isolation(self):
        self.say("Какой твой знак?")
        self.say("Ветер.", "B")
        self.assertFalse(self.core.associative.semantic.rows)
        self.say("Огонь.")
        self.assertEqual(self.say("Назови свой знак.")[2].text, "Огонь.")
        self.assertNotEqual(self.say("Назови свой знак.", "B")[2].text, "Огонь.")

    def test_restart_and_consolidation(self):
        for text in LESSON[:4]:
            self.say(text)
        self.core.consolidate_meanings()
        with TemporaryDirectory() as folder:
            for ext in ("json", "safetensors"):
                path = Path(folder) / ("state." + ext)
                self.core.save(path)
                self.core = SocialCore.load(path, backend="py")
        self.say("Мара.")
        self.assertEqual(self.say("Скажи своё имя.")[2].text, "Мара.")

    def test_questions_and_negation_do_not_teach(self):
        for text in ["Тебя зовут Лина?", "Тебя не зовут Рита.", "Как тебя зовут?"]:
            self.say(text)
        self.assertEqual(self.core.associative.semantic.rows, [])

    def test_unseen_answer_and_new_relation(self):
        self.say("Какой твой зельмар?")
        self.say("Базальт.")
        self.assertEqual(self.say("Скажи свой зельмар.")[2].text, "Базальт.")

    def test_observation_while_silent(self):
        self.core.field.regen = self.core.field.energy = 0
        voice = Mock()
        self.assertFalse(self.say("Тебя зовут Руна.", voice=voice)[0].allow_speech)
        voice.generate.assert_not_called()
        self.core.field.energy = 1
        self.assertEqual(self.say("Как тебя зовут?")[2].text, "Руна.")

    def test_no_disclosure(self):
        voice = Mock()
        for mode in ["SILENCE", "QUARANTINE"]:
            decision = SimpleNamespace(mode=mode, intent="reply", allow_speech=False)
            plan, speech = express(self.core, "A", decision, Recall("Секрет", 1.), Meaning(), None, voice)
            self.assertIsNone(plan)
            self.assertFalse(speech.text)
        voice.generate.assert_not_called()

    def test_legacy(self):
        turns = [self.say(t)[2].text for t in DOG + PAIR]
        self.assertEqual(turns[-2:], ["Барсик любит плавать.", "Мурзик любит спать."])

    def test_budget(self):
        layer = self.core.associative
        layer.capacity = 8
        for word in "абвгдежзиклмн":
            self.say(f"Твой символ{word} нефрит.")
            self.assertLessEqual(len(layer.semantic.rows), 4)
            self.assertLessEqual(len(layer), 8)

    def test_launcher(self):
        path = ROOT / "kaggle_v40.ipynb"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), notebook())
        self.assertLess(path.stat().st_size, 1000000)

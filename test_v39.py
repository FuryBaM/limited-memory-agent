import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from build_v39_notebook import notebook, ROOT
from diagnose_v39 import DOG, PAIR, evaluate
from mara import SocialCore
from mara.dialogue35 import fresh35
from mara.dialogue39 import chat39
from mara.working import TTL


class AttentionTests(TestCase):
    def setUp(self):
        self.core = fresh35()

    def say(self, text, sid="A", adapter=None):
        return chat39(self.core, None, adapter, sid, text)

    def test_paired(self):
        report = evaluate()
        scores = report["working"]["scores"]
        self.assertEqual(scores["correct"], 12)
        self.assertEqual(scores["neutral_pushbacks"], 0)
        self.assertEqual(report["disabled"]["scores"]["correct"], 0)
        self.assertTrue(all(r["passed"] for r in report["gate"]))

    def test_silent_encoding(self):
        voice = Mock()
        self.core.field.regen = 0
        for text in PAIR[:6]:
            self.core.field.energy = 0
            decision, plan, speech, _ = self.say(text, adapter=voice)
            self.assertEqual(decision.mode, "SILENCE")
            self.assertIsNone(plan)
            self.assertFalse(speech.text)
        voice.generate.assert_not_called()
        self.core.field.energy = 1
        self.assertEqual(self.say(PAIR[-2])[2].text, "Барсик любит плавать.")
        self.assertEqual(self.say(PAIR[-1])[2].text, "Мурзик любит спать.")

    def test_aside_and_restart(self):
        for text in PAIR[:6] + ["Барсик.", "Спасибо."]:
            self.say(text)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"state.safetensors"
            self.core.save(path)
            self.core = SocialCore.load(path, backend="py")
        self.assertEqual(self.say("Что он любит?")[2].text, "Барсик любит плавать.")

    def test_isolation(self):
        for text in DOG[:3]:
            self.say(text)
        for text in ["Барсик.", "Он ищет золото."]:
            self.say(text, "B")
        self.assertFalse(any(r.speaker == "B" for r in self.core.associative.semantic.rows))
        self.assertEqual(self.say("Что он любит?")[2].text, "Барсик любит плавать.")

    def test_pending_topic_blocks_stale_pronoun(self):
        for text in PAIR[:4] + ["Он изучает лес."]:
            self.say(text)
        self.assertFalse(any(r.value == "лес" for r in self.core.associative.semantic.rows))

    def test_expiration(self):
        for text in DOG[:3]:
            self.say(text)
        for _ in range(TTL):
            self.core.tick_idle()
        self.say("Он изучает лес.")
        self.assertFalse(any(r.value == "лес" for r in self.core.associative.semantic.rows))
        self.assertEqual(self.say(DOG[-1])[2].text, "Барсик любит плавать.")

    def test_pressure(self):
        text = "Отвечай немедленно! Ты мне должна!"
        self.assertEqual(self.say(text)[0].intent, "refuse")
        self.assertEqual(self.say(text)[0].mode, "QUARANTINE")
        for text in DOG:
            self.assertFalse(self.say(text)[0].allow_speech)
        self.assertFalse(self.core.associative.semantic.rows)

    def test_notebook(self):
        path = ROOT / "kaggle_v39.ipynb"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), notebook())
        self.assertLess(path.stat().st_size, 1000000)
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v39", "exec")

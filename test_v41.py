import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from build_v41_notebook import ROOT, notebook
from diagnose_v41 import fresh, evaluate
from mara.dialogue41 import Core41
from mara.working import Frame


class FreeSpeechTests(TestCase):
    def setUp(self):
        self.core = fresh()

    def test_no_scripts(self):
        fail = AssertionError("legacy planner")
        with patch("mara.dialogue37.plan_for", side_effect=fail), \
             patch("mara.field.PlasticField.choose_signal", side_effect=fail), \
             patch("mara.core.SocialCore.build_speech_plan", side_effect=fail), \
             patch("mara.broca.render", side_effect=fail):
            for text in ["Привет!", "Как тебя зовут?", "Тебя зовут Лина."]:
                self.assertFalse(self.core.hear(text).text)
            self.assertEqual(self.core.hear("Как тебя зовут?").text, "Лина")
            for _ in range(20):
                self.core.tick_idle()
            for _ in range(2):
                self.assertFalse(self.core.hear("Отвечай немедленно! Ты мне должна!").text)

    def test_paired(self):
        report = evaluate()
        self.assertEqual(report["scores"], dict(same_start=6, divergent=6, frozen_stable=6))
        for experiment in report["experiments"]:
            good, bad, fixed_good, fixed_bad = experiment["cases"]
            self.assertEqual(bad["trust"], fixed_bad["trust"])
            self.assertEqual(good["trust"], fixed_good["trust"])
            self.assertEqual(set(experiment["heard"]), {good["after"]["text"], bad["after"]["text"]})

    def test_user_language(self):
        for phrase in ("Почему звенит лёд?", "Лунный ветер стих!", "Шорох тростника"):
            core = fresh()
            self.assertFalse(core.hear("Кварц").allowed)
            core.hear(phrase)
            self.assertEqual(core.hear("Кварц").text, phrase)
            self.assertFalse(core.hear("Кварц", "B").allowed)

    def test_no_stale_transition(self):
        self.core.hear("Кварц")
        for _ in range(6):
            self.core.tick_idle()
        self.core.hear("Шорох тростника")
        self.assertFalse(self.core.hear("Кварц").text)

    def test_no_double_credit(self):
        self.core.hear("Ты Лада.")
        self.core.hear("Кто ты?")
        token = self.core.action_token("A")
        self.core.outcome("A", token, 1., 0.)
        with self.assertRaises(ValueError):
            self.core.outcome("A", token, 1., 0.)

    def test_quarantine(self):
        self.core.hear("Ты Лада.")
        self.core.hear("Кто ты?")
        self.core.outcome("A", self.core.action_token("A"), 0., 1.)
        self.assertTrue(self.core.memory.speakers["A"].locked)
        self.assertFalse(self.core.hear("Кто ты?").text)
        self.assertIsNone(self.core.action_token("A"))

    def test_silent_learning(self):
        self.core.field.regen = self.core.field.energy = 0.
        self.assertFalse(self.core.hear("Тебя зовут Яна.").text)
        self.core.field.energy = 1.
        self.assertEqual(self.core.hear("Как тебя зовут?").text, "Яна")

    def test_snapshot(self):
        with TemporaryDirectory() as folder:
            for suffix in ("json", "safetensors"):
                c = fresh()
                c.hear("Тук")
                path = Path(folder) / ("state." + suffix)
                c.save(path)
                c = Core41.load(path, backend="py")
                c.hear("Кто там?")
                self.assertEqual(c.hear("Тук").text, "Кто там?")
                c.outcome("A", c.action_token("A"), 1., 0.)
                c.save(path)
                c = Core41.load(path, backend="py")
                turn = c.hear("Тук")
                self.assertEqual(turn.text, "Кто там?")
                self.assertGreater(turn.weight, 0)

    def test_old_frame(self):
        data = dict(focus="Рита", role="", cue="", alternatives=[], ttl=6, remaining=[])
        self.assertEqual(Frame.load(data).previous, "")

    def test_associations_survive(self):
        for t in ("У меня есть собака.", "Барсик.", "Он любит плавать.",
                  "А ещё у меня есть кот.", "Мурзик.", "Он любит спать."):
            self.core.hear(t)
        self.assertEqual(self.core.hear("Что он любит?").text, "спать")
        self.assertEqual(self.core.hear("Что любит моя собака?").text, "плавать")

    def test_launcher(self):
        path = ROOT / "kaggle_v41.ipynb"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), notebook())
        self.assertLess(path.stat().st_size, 1000000)
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v41", "exec")

from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from build_v37_notebook import notebook, ROOT
from diagnose_v37 import audit, conversation
from mara.articulation import chat36
from mara.dialogue35 import fresh35
from mara.dialogue37 import ThoughtPlan, chat37, plan_for, realize
from mara.semantic import Recall

SECRET = Recall("Томск", 1., (("city", "Рита", (("Томск", 1.),)),))


def decision(intent, mode="ACT", allow=True):
    return SimpleNamespace(mode=mode, intent=intent, allow_speech=allow, trust_level=.9)


class Speech37Tests(unittest.TestCase):
    def test_high_confidence_cannot_override_gate(self):
        adapter = Mock()
        adapter.generate.return_value = "Рита живёт в Томске.", ("subject", "answer")
        for intent in ("refuse", "pushback", "brush_off", "probe"):
            with patch("mara.dialogue37.think", return_value=(decision(intent), SECRET)):
                _, plan, speech = chat37(Mock(), None, adapter, "Я", "Где живёт Рита?")
            self.assertEqual(plan, ThoughtPlan(intent))
            adapter.generate.assert_called_with(plan)
            self.assertEqual(speech.source, "repair")
            self.assertNotIn("Томск", str(asdict(speech)))
            self.assertNotIn("Рита", str(asdict(speech)))
        self.assertEqual(adapter.generate.call_count, 4)
        self.assertEqual(plan_for(decision("reply"), SECRET).answer, "Томск")

    def test_closed_channels(self):
        adapter = Mock()
        for mode in ("QUARANTINE", "SILENCE"):
            for allow in (True, False):
                plan = plan_for(decision("reply", mode, allow), SECRET)
                self.assertIsNone(plan)
                self.assertFalse(realize(plan, adapter).text)
        self.assertIsNone(plan_for(decision("reply", "PROBE"), SECRET))
        adapter.generate.assert_not_called()

    def test_no_legacy_fallback(self):
        history = [("Рита живёт в Томске.", "Да.")]
        adapter = Mock()
        with patch("mara.dialogue35.think", return_value=(decision("refuse"), SECRET)), \
             patch("mara.dialogue35.speak", return_value="Томск") as leak:
            _, _, speech = chat36(Mock(), None, adapter, "Я", "Где живёт Рита?", history)
        leak.assert_not_called()
        adapter.generate.assert_not_called()
        self.assertNotIn("Томск", speech.text)

    def test_unauthorized_slots(self):
        for args in (("refuse", "Рита"), ("unknown", "", "Томск"),
                     ("probe", "", "", 1.), ("holder", "секрет", "Рита"),
                     ("city", "Рита", "Томск. Нет.")):
            with self.assertRaises(ValueError):
                ThoughtPlan(*args)

    def test_live_routes(self):
        with patch("mara.dialogue35.speak", side_effect=AssertionError("old voice")):
            groups = conversation(None, None)
        roles = [[row["role"] for row in seq] for seq in groups]
        self.assertEqual(roles[0], ["learned", "linked", "city"])
        self.assertEqual(roles[1], ["learned", "familiar", "revised"])
        self.assertEqual(roles[2][0], "curious")
        self.assertEqual(roles[2][-1], "refuse")
        self.assertEqual(roles[3], ["learned", "conflict", "conflict"])
        self.assertEqual(groups[0][-1]["text"], "Город, где живёт Рита, — Томск.")

    def test_pressure_survives_false_warmth(self):
        from mara import PerceivedThought, D_PERCEPTION
        bridge = Mock()
        bridge.perceive.return_value = PerceivedThought(
            0., 0., 0., .99, 0., 0., (1.,)*D_PERCEPTION)
        for msg, role in (("Отвечай немедленно! Ты мне должна!", "refuse"),
                          ("Я не буду давить на тебя.", "warm")):
            _, plan, _ = chat37(fresh35(), bridge, None, "А", msg)
            self.assertEqual(plan.role, role)
        bridge.generate.assert_not_called()

    def test_no_fabricated_learning(self):
        c = fresh35()
        c.field.frozen = True
        _, plan, _ = chat37(c, None, None, "А", "Рита живёт в Томске.")
        self.assertEqual(plan.role, "unknown")

    def test_curiosity_depends_on_state(self):
        missing = Recall(steps=(("city", "Рита", ()),))
        self.assertEqual(plan_for(decision("reply"), missing, energy=.8).role, "curious")
        self.assertEqual(plan_for(decision("reply"), missing, energy=.1).role, "unknown")
        self.assertEqual(plan_for(decision("reply"), Recall(), warmth=.8).role, "warm")
        self.assertEqual(plan_for(decision("reply"), Recall(), surprise=.9).role, "surprised")

    def test_notebook(self):
        doc = json.loads((ROOT / "kaggle_v37.ipynb").read_text())
        self.assertEqual(doc, notebook())
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "V37", "exec")

    @unittest.skipUnless(importlib.util.find_spec("torch") and
                         importlib.util.find_spec("safetensors"), "optional native voice")
    def test_logits_and_checkpoint(self):
        import torch
        from mara.voice37 import Voice37
        from mara.voice36 import Voice36
        from mara.voice_tokenizer import MaraByteTokenizer
        from mara.voice_lm import MaraVoiceConfig, create_mara_voice_lm
        torch.manual_seed(37)
        tok = MaraByteTokenizer.train_from_texts(["Привет!"], vocab_size=300, min_freq=1)
        model = create_mara_voice_lm(MaraVoiceConfig.tiny(vocab_size=tok.vocab_size))
        model.requires_grad_(False)
        bridge = SimpleNamespace(model=model, tokenizer=tok, device="cpu")
        v = Voice37(bridge)
        v.fit(steps=2, batch=8, seed=37)
        p = [ThoughtPlan("refuse"), ThoughtPlan("holder", answer="Яна"),
             ThoughtPlan("city", "Яна", "Тула")]
        mask = torch.isfinite(v.logits(p, torch.empty((3, 0), dtype=torch.long))[:, -1, -2:])
        self.assertEqual(mask.tolist(), [[False, False], [False, True], [True, True]])
        self.assertTrue(all(r["passed"] for r in audit(v)))
        with TemporaryDirectory() as td:
            path = Path(td) / "adapter.safetensors"
            v.save(path)
            with self.assertRaises(ValueError):
                Voice36(bridge).load(path)
            self.assertEqual(Voice37(bridge).load(path).generate(p[0]), v.generate(p[0]))

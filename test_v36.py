import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from build_v36_notebook import notebook, ROOT
from diagnose_v35 import CASES
from mara.articulation import accepted, articulate, make_plan, chat36
from mara.dialogue35 import fresh35
from mara.semantic import Recall

REPLY = SimpleNamespace(mode="ACT", allow_speech=True, intent="reply")
CITY = Recall("Томск", .76, (("holder", "зелен блокнот", (("Рита", .875),)),
                             ("city", "Рита", (("Томск", .87),))))


class ArticulationTests(unittest.TestCase):
    def test_semantic_plan(self):
        plan = make_plan(CITY)
        self.assertEqual((plan.subject, plan.role, plan.answer), ("Рита", "city", "Томск"))
        self.assertTrue(accepted(plan, "Город, где живёт Рита, — Томск."))
        for wrong in ("Нет. Томск.", "Светлана.", "Город, где живёт Юля, — Томск.",
                      "Томск или Омск", "Хранитель — Томск.", "Томск?"):
            self.assertFalse(accepted(plan, wrong))

    def test_repair_is_explicit(self):
        adapter = Mock()
        adapter.generate.return_value = "Светлана.", ()
        result = articulate(REPLY, CITY, adapter)
        self.assertEqual((result.text, result.candidate, result.source),
                         ("Томск.", "Светлана.", "repair"))
        adapter.generate.return_value = "Город — Томск.", ("answer",)
        self.assertEqual(articulate(REPLY, CITY, adapter).source, "pointer")
        self.assertEqual(articulate(REPLY, CITY).source, "copy_only")

    def test_no_speech_no_adapter(self):
        adapter = Mock()
        for mode in ("SILENCE", "QUARANTINE"):
            decision = SimpleNamespace(allow_speech=False, mode=mode, intent="none")
            self.assertEqual(articulate(decision, CITY, adapter).text, "")
        refuse = SimpleNamespace(allow_speech=True, mode="ACT", intent="refuse")
        self.assertFalse(articulate(refuse, CITY, adapter).text)
        self.assertFalse(articulate(REPLY, Recall(), adapter).text)
        adapter.generate.assert_not_called()

    def test_real_dialogue_copy_only(self):
        c, history = fresh35(), []
        for text in ("Рита живёт в Томске.", "Зелёный блокнот хранит Рита.",
                     "В каком городе живёт хранитель зелёного блокнота?"):
            decision, recall, speech = chat36(c, None, None, "Я", text, history)
        self.assertEqual(recall.answer, "Томск")
        self.assertEqual(speech.text, "Томск.")
        self.assertEqual(history[-1][1], speech.text)

    def test_notebook(self):
        doc = json.loads((ROOT / "kaggle_v36.ipynb").read_text())
        self.assertEqual(doc, notebook())
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "V36", "exec")

    @unittest.skipUnless(importlib.util.find_spec("torch") and
                         importlib.util.find_spec("safetensors"), "optional native voice")
    def test_adapter_isolated_and_reproducible(self):
        import torch
        from mara.voice36 import Voice36, examples
        from mara.voice_tokenizer import MaraByteTokenizer
        from mara.voice_lm import MaraVoiceConfig, create_mara_voice_lm
        keys = {key for case in CASES for key in case[0] + case[2]}
        for plan in examples(1280, 36):
            self.assertFalse({plan.subject, plan.answer} & keys)
        torch.manual_seed(36)
        tok = MaraByteTokenizer.train_from_texts(["Привет!"], vocab_size=300, min_freq=1)
        model = create_mara_voice_lm(MaraVoiceConfig.tiny(vocab_size=tok.vocab_size))
        model.requires_grad_(False)
        original = {k: v.clone() for k, v in model.state_dict().items()}
        bridge = SimpleNamespace(model=model, tokenizer=tok, device="cpu")
        v = Voice36(bridge)
        initial = v.layers["role"].weight.detach().clone()
        v.fit(steps=3, batch=4)
        self.assertFalse(torch.equal(initial, v.layers["role"].weight))
        for k, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(original[k], tensor))
        plan = make_plan(CITY)
        self.assertFalse(v.generate(plan, copy=False)[1])
        with TemporaryDirectory() as td:
            path = Path(td) / "adapter.safetensors"
            v.save(path)
            other = Voice36(bridge).load(path)
            self.assertEqual(v.generate(plan), other.generate(plan))

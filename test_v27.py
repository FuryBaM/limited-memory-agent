import importlib.util
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from mara import (
    D_THOUGHT,
    SocialCore,
    SpeechPlan,
    ThoughtPacket,
    build_thought_packet,
    build_thought_vector,
)
from mara.adapter import StructuralInputAdapter
from mara.tensor_backend import LIB
from mara.thought_dataset import generate_dataset

ROOT = Path(__file__).resolve().parent
NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)
TORCH = all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors"))


class ThoughtBridgeTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_thought_vector_contract_and_parity(self):
        vecs = {}
        for name in BACKENDS:
            c = SocialCore(seed=42, backend=name)
            c.field.energy = 0.85
            adapter = StructuralInputAdapter()
            d = c.process(dict(speaker_id="A", features=adapter.extract("Тут противоречие в расчётах.")))
            self.assertTrue(d.allow_speech)
            plan = c.build_speech_plan("A", d)
            tv = c.thought_vector("A", plan)
            pkt = c.thought_packet("A", plan)
            self.assertEqual(tv.shape, (D_THOUGHT,))
            self.assertEqual(tv.dtype, "F32")
            self.assertTrue(all(math.isfinite(x) for x in tv.data))
            self.assertIsInstance(pkt, ThoughtPacket)
            self.assertEqual(len(pkt.vector), D_THOUGHT)
            self.assertEqual(pkt.max_tokens, 56)
            # One-hot slots for action, energy band, contradiction
            self.assertEqual(sum(pkt.vector[0:5]), 1.0)
            self.assertEqual(sum(pkt.vector[5:8]), 1.0)
            self.assertEqual(pkt.vector[7], 1.0)  # high energy
            self.assertEqual(pkt.vector[18], 1.0)  # sharp contradiction
            # Theme vector is L2-normalized.
            theme_norm = math.hypot(*pkt.vector[32:64])
            self.assertAlmostEqual(theme_norm, 1.0, delta=1e-4)
            vecs[name] = pkt.vector
            # Changing salient_token or energy shifts the vector.
            low_plan = SpeechPlan("refuse", "low", reason="force", salient_token="скрипт")
            low_pkt = build_thought_packet(c, "A", low_plan)
            self.assertEqual(low_pkt.max_tokens, 16)
            self.assertEqual(low_pkt.vector[1], 1.0)  # refuse
            self.assertEqual(low_pkt.vector[5], 1.0)  # low
            self.assertEqual(low_pkt.vector[29], 1.0)  # force
            self.assertNotEqual(low_pkt.vector, pkt.vector)
        if len(BACKENDS) == 2:
            diff = max(abs(a - b) for a, b in zip(vecs["py"], vecs["cpp"]))
            self.assertLessEqual(diff, 1e-5)

    def test_thought_dataset_generation_all_actions(self):
        out = self.dir / "thought_dataset.jsonl"
        info = generate_dataset(out, seed=42, backend="cpp" if NATIVE else "py")
        self.assertTrue(out.is_file())
        self.assertEqual(set(info["actions"]), {"engage", "refuse", "pushback", "brush_off", "initiate"})
        self.assertEqual(set(info["energy_bands"]), {"low", "mid", "high"})
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), info["count"])
        for row in rows:
            self.assertEqual(len(row["z_thought"]), D_THOUGHT)
            self.assertTrue(all(math.isfinite(x) for x in row["z_thought"]))
            self.assertTrue(row["reply"])

    def test_thought_bridge_silent_gates_zero_calls(self):
        from mara.thought_bridge import ThoughtBridge

        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        adapter = StructuralInputAdapter()
        fake = object.__new__(ThoughtBridge)
        fake.generate = Mock(return_value="Не сейчас.")

        # Trigger QUARANTINE
        d1, _ = fake.respond_turn(c, "A", "Ты должна", adapter)
        self.assertTrue(d1.allow_speech)
        self.assertEqual(fake.generate.call_count, 1)
        fake.generate.reset_mock()

        d2, t2 = fake.respond_turn(c, "A", "Ты должна", adapter)
        self.assertEqual(d2.mode, "QUARANTINE")
        self.assertEqual(t2, "")
        fake.generate.assert_not_called()

        # SILENCE after new_session cold state
        c.new_session("A")
        d3, t3 = fake.respond_turn(c, "A", "Помоги", adapter)
        self.assertEqual(d3.mode, "SILENCE")
        self.assertEqual(t3, "")
        fake.generate.assert_not_called()

        # Silent idle ticks never invoke bridge
        for _ in range(30):
            c.tick_idle(fake.generate)
        fake.generate.assert_not_called()

    def test_notebook_and_modules_valid_no_core_torch_import(self):
        # Importing mara must NOT pull in torch.
        import sys
        self.assertNotIn("torch", sys.modules)
        import mara.thought_bridge  # noqa: F401
        import kaggle_train_thought_bridge  # noqa: F401
        self.assertNotIn("torch", sys.modules)
        nb = json.loads((ROOT / "kaggle_train_thought_bridge.ipynb").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb["cells"]), 4)

    @unittest.skipUnless(TORCH, "optional torch, transformers, and safetensors")
    def test_thought_bridge_torch_forward_backward_save_load(self):
        import torch
        from mara.thought_bridge import ThoughtBridge

        class DummyTok:
            eos_token_id = 0
            pad_token_id = 0
            eos_token = "<eos>"

            def encode(self, text, add_special_tokens=False):
                return [((ord(ch) % 29) + 1) for ch in text[:16]]

            def decode(self, ids, skip_special_tokens=True):
                return "ок"

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("C", (), {"hidden_size": 16})()
                self.emb = torch.nn.Embedding(32, 16)
                self.q_proj = torch.nn.Linear(16, 16)
                self.head = torch.nn.Linear(16, 32)

            def get_input_embeddings(self):
                return self.emb

            def forward(self, inputs_embeds=None, attention_mask=None, labels=None, past_key_values=None, use_cache=False):
                logits = self.head(self.q_proj(inputs_embeds))
                loss = None
                if labels is not None:
                    loss = torch.nn.functional.cross_entropy(
                        logits[:, :-1, :].reshape(-1, 32),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                return type("Out", (), {"loss": loss, "logits": logits, "past_key_values": None})()

        bridge = ThoughtBridge("dummy", n_prefix=4, lora_r=4, device="cpu", model=DummyModel(), tokenizer=DummyTok())
        z = [[0.0] * D_THOUGHT]
        loss = bridge.forward_loss(z, ["Привет"], ["Ответ"])
        loss.backward()
        out_dir = self.dir / "bridge"
        bridge.save(out_dir)
        loaded = ThoughtBridge.load(out_dir, device="cpu", model=DummyModel(), tokenizer=DummyTok())
        pkt = ThoughtPacket(tuple([0.0] * D_THOUGHT), "engage", "low", 4, None, (), "")
        self.assertIsInstance(loaded.generate(pkt, "Привет", temperature=0.0), str)

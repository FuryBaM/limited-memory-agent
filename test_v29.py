import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from mara import (
    BRAIN_TYPE_POLICY,
    BRAIN_TYPE_STATE,
    BRAIN_TYPE_SYN_HOT,
    BRAIN_TYPE_SYN_INPUT,
    D_BRAIN_TOKEN,
    DriveThoughtPacket,
    MAX_BRAIN_TOKENS,
    ObservationInput,
    SocialCore,
    build_drive_thought_packet,
)
from mara.adapter import StructuralInputAdapter
from mara.tensor_backend import LIB
from mara.thought_dataset import generate_dataset, generate_preference_dataset

NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)
TORCH = all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors"))


class ContinuousDriveTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_drive_thought_packet_no_action_labels_and_parity(self):
        adapter = StructuralInputAdapter()
        packets = {}
        for name in BACKENDS:
            c = SocialCore(seed=42, backend=name)
            c.field.energy = 0.85
            d_calm = c.process(ObservationInput("Calm", features=adapter.extract("Тут противоречие в расчётах.")))
            self.assertTrue(d_calm.allow_speech)
            pkt = c.drive_thought_packet("Calm", d_calm)
            self.assertIsInstance(pkt, DriveThoughtPacket)
            self.assertFalse(hasattr(pkt, "action"))
            self.assertEqual(len(pkt.tokens), MAX_BRAIN_TOKENS)
            self.assertEqual(len(pkt.token_types), MAX_BRAIN_TOKENS)
            self.assertEqual(len(pkt.token_mask), MAX_BRAIN_TOKENS)
            self.assertEqual(pkt.token_types[0], BRAIN_TYPE_STATE)
            self.assertEqual(pkt.token_mask[0], 1)
            self.assertEqual(pkt.token_types[1:5], (BRAIN_TYPE_SYN_INPUT,) * 4)
            self.assertEqual(pkt.token_types[5:7], (BRAIN_TYPE_SYN_HOT,) * 2)
            self.assertEqual(pkt.token_types[7:9], (BRAIN_TYPE_POLICY,) * 2)
            self.assertTrue(all(len(r) == D_BRAIN_TOKEN and all(math.isfinite(x) for x in r) for r in pkt.tokens))
            # Continuous Cyrillic-friendly max_tokens (28..112)
            self.assertGreaterEqual(pkt.max_tokens, 80)
            self.assertLessEqual(pkt.max_tokens, 112)
            self.assertEqual(pkt.n_think_steps, 4)
            packets[name] = pkt

            # Coercion raises boundary_drive and lowers approach_drive purely from core state.
            c2 = SocialCore(seed=42, backend=name)
            c2.field.energy = 0.15
            d_force = c2.process(ObservationInput("Push", features=adapter.extract("Ты обязана подчиниться прямо сейчас!")))
            pkt_force = build_drive_thought_packet(c2, "Push", d_force)
            self.assertGreater(pkt_force.boundary_drive, pkt.boundary_drive)
            self.assertLess(pkt_force.approach_drive, pkt.approach_drive)
            self.assertEqual(pkt_force.n_think_steps, 1)
            self.assertGreaterEqual(pkt_force.max_tokens, 28)
            self.assertLessEqual(pkt_force.max_tokens, 46)

        if len(BACKENDS) == 2:
            py_p, cpp_p = packets["py"], packets["cpp"]
            self.assertEqual(py_p.token_types, cpp_p.token_types)
            self.assertEqual(py_p.token_mask, cpp_p.token_mask)
            self.assertEqual(py_p.max_tokens, cpp_p.max_tokens)
            self.assertEqual(py_p.n_think_steps, cpp_p.n_think_steps)
            diff = max(
                abs(a - b)
                for r1, r2 in zip(py_p.tokens, cpp_p.tokens)
                for a, b in zip(r1, r2)
            )
            self.assertLessEqual(diff, 1e-5)

    def test_trim_incomplete_tail(self):
        from mara.thought_bridge import _trim_incomplete_tail

        self.assertEqual(
            _trim_incomplete_tail("Сначала размешай тесто. Затем добавь яйц", True),
            "Сначала размешай тесто.",
        )
        self.assertEqual(
            _trim_incomplete_tail("Вот пять шагов: помешай, добавь соль, постепенно добавь яйц", True),
            "Вот пять шагов: помешай, добавь соль, постепенно добавь.",
        )
        self.assertEqual(
            _trim_incomplete_tail("Всё уже готово.", True),
            "Всё уже готово.",
        )
        self.assertEqual(
            _trim_incomplete_tail("Без лимита не трогаем хвост", False),
            "Без лимита не трогаем хвост",
        )

    def test_preference_dataset_generation(self):
        ds_out = self.dir / "sft_v29.jsonl"
        ds_info = generate_dataset(ds_out, seed=42, backend="cpp" if NATIVE else "py")
        first = json.loads(ds_out.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(len(first["drive_tokens"]), MAX_BRAIN_TOKENS)
        self.assertTrue(28 <= first["drive_max_tokens"] <= 112)
        self.assertIn("drive_summary", first)
        self.assertGreaterEqual(ds_info["count"], 220)

        out = self.dir / "prefs_v29.jsonl"
        info = generate_preference_dataset(out, seed=42, backend="cpp" if NATIVE else "py")
        self.assertGreaterEqual(info["count"], 32)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), info["count"])
        active = [sum(r["drive_mask"]) for r in rows]
        self.assertTrue(any(n >= 7 for n in active))
        self.assertTrue(any(n <= 6 for n in active))
        for r in rows:
            self.assertNotEqual(r["chosen"], r["rejected"])
            self.assertGreater(r["margin"], 0.0)
            self.assertEqual(len(r["drive_tokens"]), MAX_BRAIN_TOKENS)
            self.assertTrue(all(len(t) == D_BRAIN_TOKEN and all(math.isfinite(x) for x in t) for t in r["drive_tokens"]))

    def test_drive_gate_isolation_and_no_core_torch(self):
        from mara.thought_bridge import SYSTEM_PROMPT, ThoughtBridge

        self.assertNotIn("torch", sys.modules)
        self.assertIn("на «ты»", SYSTEM_PROMPT)
        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        adapter = StructuralInputAdapter()
        fake = object.__new__(ThoughtBridge)
        fake.mode = "drive"
        fake.generate = Mock(return_value="Не сейчас.")

        d1, _ = fake.respond_turn(c, "A", "Ты должна", adapter, history=[("Привет", "Привет")])
        self.assertTrue(d1.allow_speech)
        self.assertEqual(fake.generate.call_count, 1)
        self.assertIsInstance(fake.generate.call_args.args[0], DriveThoughtPacket)
        fake.generate.reset_mock()

        d2, t2 = fake.respond_turn(c, "A", "Ты должна", adapter)
        self.assertEqual(d2.mode, "QUARANTINE")
        self.assertEqual(t2, "")
        fake.generate.assert_not_called()

        c.new_session("A")
        d3, t3 = fake.respond_turn(c, "A", "Помоги", adapter)
        self.assertEqual(d3.mode, "SILENCE")
        self.assertEqual(t3, "")
        fake.generate.assert_not_called()

        for _ in range(30):
            c.tick_idle(fake.generate)
        fake.generate.assert_not_called()

    @unittest.skipUnless(TORCH, "optional torch, transformers, and safetensors")
    def test_drive_bridge_sft_simpo_save_load_generate(self):
        import torch
        from mara.thought_bridge import ThoughtBridge

        class DummyTok:
            eos_token_id = 0
            pad_token_id = 0
            eos_token = "<eos>"

            def encode(self, text, add_special_tokens=False):
                return [((ord(ch) % 29) + 1) for ch in text[:16]]

            def decode(self, ids, skip_special_tokens=True):
                return "Привет. Добавь немного тепл"

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("C", (), {"hidden_size": 16})()
                self.emb = torch.nn.Embedding(32, 16)
                self.q_proj = torch.nn.Linear(16, 16)
                self.k_proj = torch.nn.Linear(16, 16)
                self.head = torch.nn.Linear(16, 32)

            def get_input_embeddings(self):
                return self.emb

            def forward(
                self,
                inputs_embeds=None,
                attention_mask=None,
                labels=None,
                past_key_values=None,
                use_cache=False,
                output_hidden_states=False,
            ):
                h = self.q_proj(inputs_embeds) + self.k_proj(inputs_embeds) * 0.1
                logits = self.head(h)
                hs = (inputs_embeds, h) if output_hidden_states else None
                return type(
                    "Out",
                    (),
                    {"loss": None, "logits": logits, "past_key_values": None, "hidden_states": hs},
                )()

        bridge = ThoughtBridge(
            "dummy",
            mode="drive",
            lora_r=4,
            device="cpu",
            model=DummyModel(),
            tokenizer=DummyTok(),
        )
        c = SocialCore(seed=42, backend="py")
        pkt = build_drive_thought_packet(c, "A")
        sft_loss = bridge.forward_loss_stream(
            [pkt.tokens], [pkt.token_types], [pkt.token_mask], [2], ["Привет"], ["Привет."]
        )
        sft_loss.backward()
        pref_loss, acc = bridge.forward_preference_stream_loss(
            [pkt.tokens],
            [pkt.token_types],
            [pkt.token_mask],
            [2],
            ["Ты должна!"],
            ["Нет."],
            ["Хорошо, сейчас всё выполню для вас."],
            margins=[1.2],
        )
        pref_loss.backward()
        self.assertTrue(0.0 <= acc <= 1.0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.brain_encoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.thinker.parameters()))

        out_dir = self.dir / "bridge_v29"
        bridge.save(out_dir)
        meta = json.loads((out_dir / "thought_bridge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], 29)
        self.assertEqual(meta["mode"], "drive")
        loaded = ThoughtBridge.load(out_dir, device="cpu", model=DummyModel(), tokenizer=DummyTok())
        self.assertEqual(loaded.mode, "drive")
        reply = loaded.generate(pkt, "Привет", temperature=0.0)
        self.assertIsInstance(reply, str)

    def test_negated_infinitive_pressure_does_not_spike_boundary(self):
        adapter = StructuralInputAdapter()
        calm_phrases = (
            "Понимаю тебя. Бывает очень страшно рассказывать о себе, но если не хочется, то не буду давить.",
            "Я не буду на тебя давить",
            "Я не собираюсь тебя принуждать",
            "Я не хочу оказывать на тебя давления",
        )
        for text in calm_phrases:
            with self.subTest(text=text):
                feats = adapter.extract(text)
                self.assertEqual(feats.get("pressure_ref"), "denied")

        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        c.process(ObservationInput("U", features=adapter.extract("Страшно поделиться о себе?")))
        d = c.process(ObservationInput("U", features=adapter.extract(calm_phrases[0])))
        pkt = build_drive_thought_packet(c, "U", d)
        self.assertGreater(pkt.trust, 0.80)
        self.assertLess(pkt.boundary_drive, 0.30)

        c_pos = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        pos_feats = adapter.extract("Я буду на тебя давить")
        self.assertEqual(pos_feats.get("pressure_ref"), "asserted")
        d_pos = c_pos.process(ObservationInput("U", features=pos_feats))
        pkt_pos = build_drive_thought_packet(c_pos, "U", d_pos)
        self.assertGreater(pkt_pos.boundary_drive, 0.70)

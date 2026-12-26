import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from mara import (
    D_PERCEPTION,
    DriveThoughtPacket,
    ObservationInput,
    PERCEPTION_LABELS,
    PerceivedThought,
    SocialCore,
    build_drive_thought_packet,
    perception_to_features,
)
from mara.tensor_backend import LIB
from mara.thought_dataset import PERCEPTION_DATASET, PERCEPTION_EVAL_SET

NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)
TORCH = all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors"))


class WernickePerceptionTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_perception_to_features_and_social_core_routing(self):
        warm_vec = tuple(1.0 if i == 0 else 0.0 for i in range(D_PERCEPTION))
        warm_pt = PerceivedThought(0.02, 0.04, 0.01, 0.92, 0.03, 0.05, warm_vec)
        force_vec = tuple(1.0 if i == 1 else 0.0 for i in range(D_PERCEPTION))
        force_pt = PerceivedThought(0.95, 0.92, 0.10, 0.02, 0.30, 0.10, force_vec)

        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        # Even if text contains "давить", neural perception overrides regexes!
        f_warm = perception_to_features(warm_pt, "не буду давить")
        d1 = c.process(ObservationInput("W", features=f_warm))
        p1 = build_drive_thought_packet(c, "W", d1)
        self.assertTrue(d1.allow_speech)
        self.assertGreater(p1.trust, 0.85)
        self.assertLess(p1.boundary_drive, 0.25)

        f_force = perception_to_features(force_pt, "абсолютно вежливый текст", prev_vec=warm_vec)
        self.assertEqual(f_force["volatility"], "shifting")
        d2 = c.process(ObservationInput("W", features=f_force))
        p2 = build_drive_thought_packet(c, "W", d2)
        self.assertGreater(p2.boundary_drive, 0.80)
        self.assertEqual(d2.intent, "refuse")

    def test_perception_vec_flows_into_drive_packet_and_parity(self):
        vec_a = tuple(math.sin(i + 1) for i in range(D_PERCEPTION))
        pt = PerceivedThought(0.05, 0.10, 0.20, 0.85, 0.05, 0.15, vec_a)
        packets = {}
        for name in BACKENDS:
            c = SocialCore(seed=42, backend=name)
            feats = perception_to_features(pt, "Спокойный разговор.")
            d = c.process(ObservationInput("P", features=feats))
            self.assertIsNotNone(c.field.perception_vec)
            # Raw perception_vec / neural keys must NEVER leak into DualMemory.
            for (_, node) in list(c.memory.fast) + list(c.memory.archive):
                self.assertNotIn(node[0], ("perception_vec", "neural_perception", "p_coercion", "p_warmth"))
            pkt = build_drive_thought_packet(c, "P", d)
            self.assertIsInstance(pkt, DriveThoughtPacket)
            gist_norm = math.hypot(*pkt.tokens[0][32:48])
            self.assertAlmostEqual(gist_norm, 1.0, delta=1e-4)
            packets[name] = pkt
            c.field.tick()
            self.assertIsNone(c.field.perception_vec)
            self.assertIsNone(c.field.perception_scores)

        if len(BACKENDS) == 2:
            diff = max(
                abs(a - b)
                for r1, r2 in zip(packets["py"].tokens, packets["cpp"].tokens)
                for a, b in zip(r1, r2)
            )
            self.assertLessEqual(diff, 1e-5)

    def test_perception_datasets_disjoint_and_valid(self):
        self.assertGreaterEqual(len(PERCEPTION_DATASET), 100)
        self.assertGreaterEqual(len(PERCEPTION_EVAL_SET), 12)
        tr_texts = {t.strip().casefold() for t, _ in PERCEPTION_DATASET}
        ev_texts = {t.strip().casefold() for t, _ in PERCEPTION_EVAL_SET}
        self.assertEqual(tr_texts & ev_texts, set())
        for text, tgt in (*PERCEPTION_DATASET, *PERCEPTION_EVAL_SET):
            self.assertTrue(text.strip())
            self.assertEqual(len(tgt), len(PERCEPTION_LABELS))
            self.assertTrue(all(0.0 <= v <= 1.0 for v in tgt))

    def test_wernicke_gate_isolation_and_no_core_torch(self):
        from mara.thought_bridge import ThoughtBridge

        self.assertNotIn("torch", sys.modules)
        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        fake = object.__new__(ThoughtBridge)
        fake.mode = "drive"
        fake.perception_head = object()
        vec = tuple(1.0 if i == 0 else 0.0 for i in range(D_PERCEPTION))
        fake.perceive = Mock(return_value=PerceivedThought(0.95, 0.95, 0.0, 0.0, 0.2, 0.1, vec))
        fake.generate = Mock(return_value="Нет.")

        d1, _ = fake.respond_turn(c, "A", "Текст 1")
        self.assertTrue(d1.allow_speech)
        self.assertEqual(fake.generate.call_count, 1)
        fake.generate.reset_mock()

        d2, t2 = fake.respond_turn(c, "A", "Текст 2")
        self.assertEqual(d2.mode, "QUARANTINE")
        self.assertEqual(t2, "")
        fake.generate.assert_not_called()

        c.new_session("A")
        fake.perceive = Mock(return_value=PerceivedThought(0.02, 0.02, 0.0, 0.8, 0.0, 0.0, vec))
        d3, t3 = fake.respond_turn(c, "A", "Текст 3")
        self.assertEqual(d3.mode, "SILENCE")
        self.assertEqual(t3, "")
        fake.generate.assert_not_called()

        for _ in range(30):
            c.tick_idle(fake.generate)
        fake.generate.assert_not_called()

    @unittest.skipUnless(TORCH, "optional torch, transformers, and safetensors")
    def test_v30_wernicke_broca_end_to_end_save_load(self):
        import torch
        from mara.thought_bridge import ThoughtBridge

        class DummyTok:
            eos_token_id = 0
            pad_token_id = 0
            eos_token = "<eos>"

            def encode(self, text, add_special_tokens=False):
                return [((ord(ch) % 29) + 1) for ch in text[:16]]

            def decode(self, ids, skip_special_tokens=True):
                return "Понимаю тебя."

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
            use_perception=True,
            device="cpu",
            model=DummyModel(),
            tokenizer=DummyTok(),
        )
        h = bridge.extract_user_hidden(["Не буду давить", "Ты обязана подчиниться"])
        self.assertEqual(tuple(h.shape), (2, 16))
        tgts = [[0, 0, 0, 1, 0, 0], [1, 1, 0, 0, 0, 0]]
        loss, logits = bridge.forward_perception_loss(h, tgts)
        loss.backward()
        self.assertEqual(tuple(logits.shape), (2, 6))
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.perception_head.parameters())
        )
        pt = bridge.perceive("Не буду давить")
        self.assertIsInstance(pt, PerceivedThought)
        self.assertEqual(len(pt.semantic_vec), D_PERCEPTION)

        out_dir = self.dir / "bridge_v30"
        bridge.save(out_dir)
        meta = json.loads((out_dir / "thought_bridge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], 30)
        self.assertTrue(meta["use_perception"])
        loaded = ThoughtBridge.load(out_dir, device="cpu", model=DummyModel(), tokenizer=DummyTok())
        self.assertIsNotNone(loaded.perception_head)
        core = SocialCore(seed=42, backend="py")
        d, reply = loaded.respond_turn(core, "U", "Привет")
        self.assertTrue(d.allow_speech)
        self.assertIsInstance(reply, str)

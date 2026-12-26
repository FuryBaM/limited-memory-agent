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
    BrainThoughtPacket,
    D_BRAIN_TOKEN,
    D_THOUGHT,
    MAX_BRAIN_TOKENS,
    ObservationInput,
    SocialCore,
    SpeechPlan,
    build_brain_thought_packet,
)
from mara.adapter import StructuralInputAdapter
from mara.tensor_backend import LIB
from mara.thought_dataset import SCENARIOS, UNSEEN_EVAL_SCENARIOS, generate_dataset

ROOT = Path(__file__).resolve().parent
NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)
TORCH = all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors"))


class BrainSignalStreamTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_brain_thought_packet_contract_and_parity(self):
        packets = {}
        adapter = StructuralInputAdapter()
        for name in BACKENDS:
            c = SocialCore(seed=42, backend=name)
            c.field.energy = 0.85
            d = c.process(ObservationInput("A", features=adapter.extract("Тут противоречие в расчётах.")))
            self.assertTrue(d.allow_speech)
            plan = c.build_speech_plan("A", d)
            pkt = c.brain_thought_packet("A", plan)
            self.assertIsInstance(pkt, BrainThoughtPacket)
            self.assertEqual(len(pkt.tokens), MAX_BRAIN_TOKENS)
            self.assertEqual(len(pkt.token_types), MAX_BRAIN_TOKENS)
            self.assertEqual(len(pkt.token_mask), MAX_BRAIN_TOKENS)
            self.assertEqual(pkt.token_types[0], BRAIN_TYPE_STATE)
            self.assertEqual(pkt.token_mask[0], 1)
            self.assertEqual(pkt.token_types[1:5], (BRAIN_TYPE_SYN_INPUT,) * 4)
            self.assertEqual(pkt.token_types[5:7], (BRAIN_TYPE_SYN_HOT,) * 2)
            self.assertEqual(pkt.token_types[7:9], (BRAIN_TYPE_POLICY,) * 2)
            self.assertEqual(len(pkt.vector), D_THOUGHT)
            for row, mask in zip(pkt.tokens, pkt.token_mask):
                self.assertEqual(len(row), D_BRAIN_TOKEN)
                self.assertTrue(all(math.isfinite(x) for x in row))
                if mask == 0:
                    self.assertTrue(all(x == 0.0 for x in row))
            # Dynamic thinking steps by energy & contradiction
            self.assertEqual(pkt.n_think_steps, 4)  # high + sharp contradiction
            mid_calm = SpeechPlan("engage", "mid", surprise_band="low", contradiction="none")
            mid_sharp = SpeechPlan("engage", "mid", surprise_band="low", contradiction="sharp")
            high_calm = SpeechPlan("engage", "high", surprise_band="low", contradiction="none")
            low_sharp = SpeechPlan("engage", "low", surprise_band="high", contradiction="sharp")
            self.assertEqual(build_brain_thought_packet(c, "A", low_sharp).n_think_steps, 1)
            self.assertEqual(build_brain_thought_packet(c, "A", mid_calm).n_think_steps, 2)
            self.assertEqual(build_brain_thought_packet(c, "A", mid_sharp).n_think_steps, 3)
            self.assertEqual(build_brain_thought_packet(c, "A", high_calm).n_think_steps, 3)
            packets[name] = pkt

        if len(BACKENDS) == 2:
            py_p, cpp_p = packets["py"], packets["cpp"]
            self.assertEqual(py_p.token_types, cpp_p.token_types)
            self.assertEqual(py_p.token_mask, cpp_p.token_mask)
            self.assertEqual(py_p.n_think_steps, cpp_p.n_think_steps)
            max_diff = max(
                abs(a - b)
                for r1, r2 in zip(py_p.tokens, cpp_p.tokens)
                for a, b in zip(r1, r2)
            )
            self.assertLessEqual(max_diff, 1e-5)

    def test_brain_activity_reflects_live_synaptic_and_memory_state(self):
        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        adapter = StructuralInputAdapter()
        # Cold first turn
        d0 = c.process(ObservationInput("B", features=adapter.extract("Привет, сверим логи?")))
        p0 = c.build_speech_plan("B", d0)
        pkt0 = build_brain_thought_packet(c, "B", p0)
        c.record_speech("B", p0, "Да, покажи лог.")

        # Multi-turn activity populates synaptic traces, heat, and policy/memory entries.
        for msg in (
            "В базе пропали записи после миграции.",
            "Сравнили таблицу и отчёт — тут противоречие.",
            "Нашли причину в фильтре по дате, теперь цифры сошлись.",
        ):
            d = c.process(ObservationInput("B", features=adapter.extract(msg)))
            if d.allow_speech:
                pl = c.build_speech_plan("B", d)
                c.record_speech("B", pl, "Хорошо, зафиксируем.")

        # Also reinforce a synaptic token so plastic row is clearly non-zero.
        c.synaptic.update("логи", [0.5] * c.synaptic.d_plast, 0.4)
        c.field.energy = 0.78
        d1 = c.process(ObservationInput("B", features=adapter.extract("Сверим логи ещё раз?")))
        self.assertTrue(d1.allow_speech)
        p1 = c.build_speech_plan("B", d1)
        pkt1 = build_brain_thought_packet(c, "B", p1)

        # Input, hot resonant synaptic, and policy/memory slots must all be active.
        self.assertTrue(any(pkt1.token_mask[1:5]))
        self.assertTrue(any(pkt1.token_mask[5:7]))
        self.assertTrue(any(pkt1.token_mask[7:9]))
        self.assertNotEqual(pkt0.tokens, pkt1.tokens)
        self.assertGreater(sum(pkt1.token_mask), 3)

    def test_expanded_dataset_has_brain_stream_and_unseen_eval(self):
        out = self.dir / "thought_dataset_v28.jsonl"
        info = generate_dataset(out, seed=42, backend="cpp" if NATIVE else "py")
        self.assertGreaterEqual(info["count"], 220)
        self.assertGreaterEqual(info["multi_turn_count"], 20)
        self.assertGreater(info["avg_active_brain_tokens"], 2.0)
        self.assertEqual(set(info["actions"]), {"engage", "refuse", "pushback", "brush_off", "initiate"})
        self.assertEqual(set(info["energy_bands"]), {"low", "mid", "high"})
        self.assertGreaterEqual(len(UNSEEN_EVAL_SCENARIOS), 8)
        train_texts = {t.strip().casefold() for _, _, t, _ in SCENARIOS if t.strip()}
        unseen_texts = {t.strip().casefold() for _, _, t, _ in UNSEEN_EVAL_SCENARIOS if t.strip()}
        self.assertEqual(train_texts & unseen_texts, set())
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), info["count"])
        active_counts = [sum(row["brain_mask"]) for row in rows]
        self.assertTrue(any(n >= 7 for n in active_counts))
        self.assertTrue(any(n <= 6 for n in active_counts))
        for row in rows:
            self.assertEqual(len(row["z_thought"]), D_THOUGHT)
            self.assertEqual(len(row["brain_tokens"]), MAX_BRAIN_TOKENS)
            self.assertEqual(len(row["brain_types"]), MAX_BRAIN_TOKENS)
            self.assertEqual(len(row["brain_mask"]), MAX_BRAIN_TOKENS)
            self.assertTrue(1 <= row["n_think_steps"] <= 4)
            self.assertTrue(all(len(t) == D_BRAIN_TOKEN and all(math.isfinite(x) for x in t) for t in row["brain_tokens"]))
            self.assertTrue(row["reply"])

    def test_chat_template_and_parameter_groups_no_torch_import(self):
        from mara.thought_bridge import SYSTEM_PROMPT, ThoughtBridge

        self.assertNotIn("torch", sys.modules)
        self.assertIn("Мара", SYSTEM_PROMPT)
        fake = object.__new__(ThoughtBridge)
        fake.tokenizer = type(
            "ChatTok",
            (),
            {
                "chat_template": "dummy",
                "eos_token_id": 2,
                "apply_chat_template": lambda self, msgs, tokenize=False, add_generation_prompt=True: (
                    "|".join(f"{m['role']}:{m['content']}" for m in msgs) + "|assistant:"
                ),
                "encode": lambda self, txt, add_special_tokens=False: [len(txt)],
            },
        )()
        self.assertTrue(fake._uses_chat_template())
        rendered = fake._format_input_text("Привет", [("Раз", "Два")])
        self.assertIn("system:" + SYSTEM_PROMPT, rendered)
        self.assertIn("user:Раз|assistant:Два|user:Привет|assistant:", rendered)
        self.assertEqual(fake._encode_reply(" Ок"), [2, 2])

    def test_stream_gate_isolation_and_no_core_torch(self):
        from mara.thought_bridge import ThoughtBridge, format_dialogue_prompt

        self.assertNotIn("torch", sys.modules)
        prompt = format_dialogue_prompt("Вопрос", [("Привет", "Здравствуй")])
        self.assertIn("Собеседник: Привет", prompt)
        self.assertIn("Мара: Здравствуй", prompt)
        self.assertTrue(prompt.endswith("Собеседник: Вопрос\nМара:"))

        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        adapter = StructuralInputAdapter()
        fake = object.__new__(ThoughtBridge)
        fake.mode = "stream"
        fake.generate = Mock(return_value="Не сейчас.")

        d1, _ = fake.respond_turn(c, "A", "Ты должна", adapter, history=[("Привет", "Привет")])
        self.assertTrue(d1.allow_speech)
        self.assertEqual(fake.generate.call_count, 1)
        self.assertIsInstance(fake.generate.call_args.args[0], BrainThoughtPacket)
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
    def test_stream_bridge_forward_backward_save_load_generate(self):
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
                loss = None
                if labels is not None:
                    loss = torch.nn.functional.cross_entropy(
                        logits[:, :-1, :].reshape(-1, 32),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                hs = (inputs_embeds, h) if output_hidden_states else None
                return type(
                    "Out",
                    (),
                    {"loss": loss, "logits": logits, "past_key_values": None, "hidden_states": hs},
                )()

        bridge = ThoughtBridge(
            "dummy",
            mode="stream",
            lora_r=4,
            device="cpu",
            model=DummyModel(),
            tokenizer=DummyTok(),
        )
        c = SocialCore(seed=42, backend="py")
        pkt = build_brain_thought_packet(c, "A", SpeechPlan("engage", "mid", salient_token="логи"))
        loss = bridge.forward_loss_stream(
            [pkt.tokens, pkt.tokens],
            [pkt.token_types, pkt.token_types],
            [pkt.token_mask, pkt.token_mask],
            [2, 3],
            ["Привет", "Сверим?"],
            ["Привет.", "Да."],
            histories=[[("Ок", "Ок")], []],
        )
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.brain_encoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.thinker.parameters()))
        self.assertTrue(any(p.grad is not None for n, p in bridge.model.named_parameters() if "lora_B" in n))

        out_dir = self.dir / "bridge_v28"
        bridge.save(out_dir)
        meta = json.loads((out_dir / "thought_bridge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], 28)
        self.assertEqual(meta["mode"], "stream")
        self.assertIn("emb_std", meta)
        self.assertTrue(isinstance(bridge.brain_encoder.out_scale, torch.nn.Parameter))
        self.assertTrue(isinstance(bridge.thinker.out_scale, torch.nn.Parameter))
        groups = bridge.parameter_groups(lr_brain=5e-4, lr_lora=3e-5, weight_decay=0.05)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["lr"], 5e-4)
        self.assertEqual(groups[1]["lr"], 3e-5)
        loaded = ThoughtBridge.load(out_dir, device="cpu", model=DummyModel(), tokenizer=DummyTok())
        self.assertEqual(loaded.mode, "stream")
        reply = loaded.generate(pkt, "Привет", history=[("Ок", "Ок")], temperature=0.0)
        self.assertIsInstance(reply, str)

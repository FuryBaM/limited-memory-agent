import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from kaggle_train_mara_voice import (
    _clean_russian_text,
    _extract_row_text,
    _is_clean_russian_line,
    _parse_hf_source_spec,
)
from mara import (
    D_PERCEPTION,
    ObservationInput,
    PerceivedThought,
    SleepReplayBuffer,
    SocialCore,
    build_drive_thought_packet,
    perception_to_features,
)
from mara.sleep import sleep_consolidate
from mara.voice_lm import MaraVoiceConfig
from mara.voice_tokenizer import MaraByteTokenizer

TORCH_SF = all(importlib.util.find_spec(x) for x in ("torch", "safetensors"))


class MultiSourceAndSleepTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_extract_row_text_all_hf_schemas(self):
        self.assertEqual(_parse_hf_source_spec("Den4ikAI/russian_dialogues::5000"), ("Den4ikAI/russian_dialogues", "", 5000))
        self.assertEqual(_parse_hf_source_spec("wikimedia/wikipedia:20231101.ru:8000"), ("wikimedia/wikipedia", "20231101.ru", 8000))

        self.assertIn("<|user|>Привет<|eos|>\n<|mara|>Привет!<|eos|>", _extract_row_text({"question": "Привет", "answer": "Привет!", "relevance": 1}))
        self.assertEqual(_extract_row_text({"question": "Привет", "answer": "Бред", "relevance": 0}), "")
        self.assertIn("<|user|>Как дела?<|eos|>\n<|mara|>Хорошо.<|eos|>", _extract_row_text({"context": "Как дела?", "response": "Хорошо."}))
        self.assertIn("<|mara|>Ок<|eos|>", _extract_row_text({"messages": [{"role": "user", "content": "Эй"}, {"role": "assistant", "content": "Ок"}]}))
        self.assertIn("<|user|>Раз<|eos|>\n<|mara|>Два<|eos|>", _extract_row_text({"dialogue": ["Раз", "Два"]}))
        self.assertEqual(_extract_row_text({"translation": {"en": "Hi", "ru": "Привет из субтитров"}}), "Привет из субтитров")
        self.assertEqual(_extract_row_text({"text": "Длинный фрагмент классической русской прозы."}), "Длинный фрагмент классической русской прозы.")

    def test_clean_russian_text_and_bos_packing(self):
        # Clean Russian prose and dialogues pass intact.
        dlg = "<|user|>Привет, как дела?<|eos|>\n<|mara|>Всё спокойно, спасибо.<|eos|>"
        self.assertEqual(_clean_russian_text(dlg), dlg)
        self.assertTrue(_is_clean_russian_line("В настоящее время это работает спокойно."))

        # Noisy Wikipedia lines are filtered out while clean paragraphs remain.
        noisy_lines = [
            "łγГеіՊ'êτνїσθοοεαοऺ",
            "FDCCA MIISTP№ 4",
            "x+140, M, elask, Ma9, F",
            "ρια ؗ χ τίτ ν ά подземные рождение",
        ]
        for line in noisy_lines:
            self.assertFalse(_is_clean_russian_line(line), f"expected noisy: {line!r}")

        mixed = "\n".join(
            [
                "В настоящее время мы проверяем логи.",
                *noisy_lines,
                "Теория помогает понять поведение системы.",
            ]
        )
        cleaned = _clean_russian_text(mixed)
        self.assertEqual(
            cleaned,
            "В настоящее время мы проверяем логи.\nТеория помогает понять поведение системы.",
        )

        # Broken half-dialogue (one side non-Russian garbage) is dropped entirely.
        broken_dlg = "<|user|>FDCCA MIISTP№ 4<|eos|>\n<|mara|>Всё спокойно.<|eos|>"
        self.assertEqual(_clean_russian_text(broken_dlg), "")

        # Token packing with add_special_tokens=True includes <|bos|> and avoids double <|eos|>.
        tok = MaraByteTokenizer.train_from_texts([dlg], vocab_size=320, min_freq=1)
        ids = tok.encode(dlg, add_special_tokens=True)
        self.assertEqual(ids[0], tok.bos_token_id)
        self.assertEqual(ids[-1], tok.eos_token_id)
        packed = list(ids)
        if packed[-1] != tok.eos_token_id:
            packed.append(tok.eos_token_id)
        self.assertEqual(len(packed), len(ids))

    def test_sleep_replay_buffer_hygiene_eviction_and_persistence(self):
        buf = SleepReplayBuffer(capacity=2)
        c = SocialCore(seed=42, backend="py")
        pkt = build_drive_thought_packet(c, "A")

        # Strict hygiene gate rejections
        self.assertFalse(buf.record("Ты должна", "Нет.", pkt, prev_delta=0.3, trust=0.9, coercion=0.8))
        self.assertFalse(buf.record("Давай", "Нет.", pkt, prev_delta=0.3, trust=0.9, pressure=0.7))
        self.assertFalse(buf.record("Плохо", "Ок", pkt, prev_delta=-0.2, trust=0.9))
        self.assertFalse(buf.record("Риск", "Ок", pkt, prev_delta=0.2, trust=0.3))
        self.assertFalse(buf.record("Вред", "Ок", pkt, prev_delta=0.2, trust=0.9, harm=0.5))
        self.assertEqual(len(buf), 0)

        # Clean positive episodes accepted + coldest eviction
        self.assertTrue(buf.record("Привет", "Привет!", pkt, prev_delta=0.1, trust=0.9))
        self.assertTrue(buf.record("Спасибо", "Рада помочь.", pkt, prev_delta=0.5, trust=0.95))
        self.assertTrue(buf.record("Супер", "Договорились.", pkt, prev_delta=0.3, trust=0.92))
        self.assertEqual(len(buf), 2)
        hot = buf.hot_episodes()
        self.assertEqual(hot[0].user, "Спасибо")

        # Persistence round-trip
        dump = buf.dump()
        buf2 = SleepReplayBuffer(capacity=4)
        buf2.restore(dump)
        self.assertEqual(len(buf2), 2)
        self.assertEqual(buf2.hot_episodes()[0].reply, "Рада помочь.")

    def test_sleep_consolidate_guards_and_no_core_torch(self):
        self.assertNotIn("torch", sys.modules)
        c = SocialCore(seed=42, backend="py")
        buf = SleepReplayBuffer(capacity=4)
        r_empty = sleep_consolidate(None, c, buf)
        self.assertFalse(r_empty.ran)
        self.assertEqual(r_empty.reason, "empty_buffer")

        pkt = build_drive_thought_packet(c, "A")
        buf.record("Привет", "Привет!", pkt, prev_delta=0.3, trust=0.9)
        c.self_regulation.streak = 5  # overload
        r_stress = sleep_consolidate(None, c, buf)
        self.assertFalse(r_stress.ran)
        self.assertEqual(r_stress.reason, "stress_not_calm")
        self.assertNotIn("torch", sys.modules)

    @unittest.skipUnless(TORCH_SF, "optional torch and safetensors")
    def test_sleep_consolidate_update_and_rollback_on_mara_voice(self):
        import torch
        from mara.thought_bridge import ThoughtBridge
        from mara.voice_lm import create_mara_voice_lm

        tok = MaraByteTokenizer.train_from_texts(["Привет! Спасибо, спокойно поговорим."], vocab_size=320, min_freq=1)
        cfg = MaraVoiceConfig.tiny(vocab_size=tok.vocab_size)
        model = create_mara_voice_lm(cfg)
        voice_dir = self.dir / "voice_v33"
        model.save_pretrained(voice_dir)
        tok.save(voice_dir / "mara_tokenizer.json")
        bridge = ThoughtBridge(
            str(voice_dir),
            mode="drive",
            lora_r=0,
            use_perception=True,
            use_assoc=True,
            use_steering=True,
            n_steer_layers=1,
            device="cpu",
        )
        c = SocialCore(seed=42, backend="py")
        v1 = tuple(1.0 if i == 0 else 0.0 for i in range(D_PERCEPTION))
        v2 = tuple(1.0 if i == 1 else 0.0 for i in range(D_PERCEPTION))
        c.process(ObservationInput("U", features=perception_to_features(PerceivedThought(0, 0, 0, 0.9, 0, 0, v1), "Привет")))
        d2 = c.process(ObservationInput("U", features=perception_to_features(PerceivedThought(0, 0, 0, 0.9, 0, 0, v2), "Спасибо")))
        pkt = build_drive_thought_packet(c, "U", d2)
        heat_before = c.associative.traces[0].heat

        buf = SleepReplayBuffer(capacity=8)
        buf.record("Привет", "Привет!", pkt, prev_delta=0.4, trust=0.95)
        # Build explicit tiny anchor episodes
        a_buf = SleepReplayBuffer(capacity=8)
        a_buf.record("Ок", "Хорошо.", pkt, prev_delta=0.2, trust=0.9)
        a_buf.record("Да", "Поняла.", pkt, prev_delta=0.2, trust=0.9)
        a_buf.record("Спасибо", "Пожалуйста.", pkt, prev_delta=0.2, trust=0.9)
        anchor_eps = a_buf.hot_episodes(limit=4)

        # 1) Forced rollback must restore exact pre-sleep weights and preserve buffer.
        before = bridge._adapter_state()
        rep_rb = sleep_consolidate(
            bridge, c, buf, anchor_rows=anchor_eps, steps=2, lr=1e-4, max_val_increase=-1.0
        )
        self.assertTrue(rep_rb.ran)
        self.assertTrue(rep_rb.rolled_back)
        self.assertEqual(len(buf), 1)
        after_rb = bridge._adapter_state()
        for k in before:
            self.assertTrue(torch.equal(before[k], after_rb[k]))

        # 2) Healthy sleep clears buffer and triggers gentle associative homeostasis decay.
        rep_ok = sleep_consolidate(
            bridge, c, buf, anchor_rows=anchor_eps, steps=2, lr=1e-5, max_val_increase=10.0
        )
        self.assertTrue(rep_ok.ran)
        self.assertFalse(rep_ok.rolled_back)
        self.assertEqual(len(buf), 0)
        self.assertLess(c.associative.traces[0].heat, heat_before)

import ast
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from mara import SocialCore, build_drive_thought_packet
from mara.voice_lm import MaraVoiceConfig
from mara.voice_tokenizer import MaraByteTokenizer

ROOT = Path(__file__).resolve().parent
TORCH_SF = all(importlib.util.find_spec(x) for x in ("torch", "safetensors"))


class MaraVoiceLMTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_voice_tokenizer_train_roundtrip_chat_and_save_load(self):
        corpus_path = ROOT / "v25" / "corpus.txt"
        texts = [
            "Привет! Давай спокойно разберёмся с задачей.",
            "Ты очень красивая. Спасибо, что не давишь!",
            "12345 — проверка знаков, «кавычек» и переносов.",
        ]
        if corpus_path.is_file():
            texts.append(corpus_path.read_text(encoding="utf-8", errors="ignore"))
        tok = MaraByteTokenizer.train_from_texts(texts, vocab_size=512, min_freq=2)
        self.assertGreater(len(tok.merges), 0)
        for sample in (
            "Привет! Как дела?",
            "Сверим логи и цифры: 1000 против 500.",
            "ёжик, «мысль», что-нибудь — по-человечески!",
            "<|system|>Ты — Мара.<|eos|>\n<|user|>Привет<|eos|>\n<|mara|>",
        ):
            ids = tok.encode(sample)
            self.assertEqual(tok.decode(ids, skip_special_tokens=False), sample)

        rendered = tok.apply_chat_template(
            [
                {"role": "system", "content": "Ты — Мара."},
                {"role": "user", "content": "Привет"},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.assertIn("<|system|>Ты — Мара.<|eos|>", rendered)
        self.assertTrue(rendered.endswith("<|mara|>"))

        out = self.dir / "mara_tokenizer.json"
        tok.save(out)
        loaded = MaraByteTokenizer.load(out)
        self.assertEqual(loaded.merges, tok.merges)
        self.assertEqual(loaded.encode("Привет, Мара!"), tok.encode("Привет, Мара!"))

    def test_voice_config_46m_budget_and_no_core_torch(self):
        cfg = MaraVoiceConfig()
        self.assertEqual(cfg.param_count(), 46_150_144)
        self.assertNotIn("torch", sys.modules)
        import mara.voice_lm  # noqa: F401
        self.assertNotIn("torch", sys.modules)

        nb_path = ROOT / "kaggle_train_mara_voice.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb["cells"]), 5)
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"{nb_path.name}:cell{i}")

    @unittest.skipUnless(TORCH_SF, "optional torch and safetensors (no transformers required)")
    def test_mara_voice_lm_forward_kv_cache_save_load_and_v32_bridge(self):
        import torch
        from mara.thought_bridge import ThoughtBridge
        from mara.voice_lm import create_mara_voice_lm, load_mara_voice_lm

        tok = MaraByteTokenizer.train_from_texts(
            ["Привет, Мара! Как дела? Спасибо, спокойно поговорим."], vocab_size=320, min_freq=1
        )
        cfg = MaraVoiceConfig.tiny(vocab_size=tok.vocab_size)
        model = create_mara_voice_lm(cfg)
        self.assertEqual(sum(p.numel() for p in model.parameters()), cfg.param_count())

        ids = torch.tensor([tok.encode("Привет, Мара!")], dtype=torch.long)
        out_full = model(input_ids=ids, labels=ids, output_hidden_states=True)
        self.assertIsNotNone(out_full.loss)
        self.assertEqual(len(out_full.hidden_states), cfg.n_layers + 1)

        # Verify KV-cache decode parity against full forward pass.
        model.eval()
        with torch.no_grad():
            p1 = model(input_ids=ids[:, :-1], use_cache=True)
            p2 = model(input_ids=ids[:, -1:], past_key_values=p1.past_key_values, use_cache=True)
            max_diff = float((out_full.logits[:, -1, :] - p2.logits[:, -1, :]).abs().max().item())
            self.assertLess(max_diff, 1e-4)

        voice_dir = self.dir / "voice_base"
        model.save_pretrained(voice_dir)
        tok.save(voice_dir / "mara_tokenizer.json")
        reloaded = load_mara_voice_lm(voice_dir)
        self.assertEqual(sum(p.numel() for p in reloaded.parameters()), cfg.param_count())

        # Full V32 ThoughtBridge with native MaraVoiceLM (ZERO transformers import!).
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
        self.assertTrue(bridge.is_native_voice)
        self.assertEqual(bridge.n_steer_layers, 1)
        core = SocialCore(seed=42, backend="py")
        pkt = build_drive_thought_packet(core, "U")
        toks, typs, msk = pkt.all_tokens()
        sft_loss = bridge.forward_loss_stream([toks], [typs], [msk], [2], ["Привет"], ["Привет!"])
        sft_loss.backward()
        b_dir = self.dir / "bridge_v32"
        bridge.save(b_dir)
        meta = json.loads((b_dir / "thought_bridge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], 32)
        self.assertEqual(meta["base_model"], "mara-voice")

        b_loaded = ThoughtBridge.load(b_dir, device="cpu")
        self.assertTrue(b_loaded.is_native_voice)
        d, reply = b_loaded.respond_turn(core, "U", "Привет")
        self.assertTrue(d.allow_speech)
        self.assertIsInstance(reply, str)

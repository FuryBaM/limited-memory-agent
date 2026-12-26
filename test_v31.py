import importlib.util
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mara import (
    AssociativeMemoryLayer,
    BRAIN_TYPE_ASSOC,
    BrainScale,
    D_ASSOC,
    D_BRAIN_TOKEN,
    D_PERCEPTION,
    MAX_ASSOC_TOKENS,
    MAX_BRAIN_TOKENS,
    MAX_V31_TOKENS,
    ObservationInput,
    PerceivedThought,
    SocialCore,
    build_drive_thought_packet,
    perception_to_features,
    scale_brain,
)
from mara.tensor_backend import LIB
from mara.thought_dataset import (
    PERCEPTION_DATASET,
    PERCEPTION_EVAL_SET,
    generate_dataset,
    generate_preference_dataset,
)

NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)
TORCH = all(importlib.util.find_spec(x) for x in ("torch", "transformers", "safetensors"))


class AssociativeAndPureSpeechTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_associative_layer_recall_bind_evict_scale_and_frozen(self):
        layer = AssociativeMemoryLayer(capacity=2, d_assoc=D_ASSOC)
        v1 = [1.0 if i == 0 else 0.0 for i in range(D_ASSOC)]
        v2 = [1.0 if i == 1 else 0.0 for i in range(D_ASSOC)]
        v3 = [1.0 if i == 2 else 0.0 for i in range(D_ASSOC)]

        self.assertTrue(layer.bind(v1, v2, 0.8, trust=0.9, energy=0.7))
        self.assertEqual(len(layer), 1)
        # Merge on near-identical cue
        self.assertTrue(layer.bind(v1, v2, 0.4, trust=0.8, energy=0.6))
        self.assertEqual(len(layer), 1)
        self.assertEqual(layer.traces[0].obs, 2)

        rec = layer.recall(v1, top_k=2)
        self.assertGreater(rec.resonance, 0.99)
        self.assertGreater(rec.valence, 0.4)
        self.assertAlmostEqual(rec.recalled_vec[1], 1.0, delta=1e-4)

        # Fill capacity and trigger deterministic coldest eviction
        layer.bind(v2, v3, -0.5, trust=0.4, energy=0.3)
        self.assertEqual(len(layer), 2)
        layer.decay(0.9)
        layer.bind(v3, v1, 0.2, trust=0.6, energy=0.5)
        self.assertEqual(len(layer), 2)
        # v1 trace had higher heat/obs so it must survive eviction.
        self.assertGreater(layer.recall(v1).resonance, 0.99)

        grown = layer.resized(8)
        self.assertEqual(grown.capacity, 8)
        self.assertEqual(len(grown), 2)

        frozen = AssociativeMemoryLayer(capacity=4, d_assoc=D_ASSOC, frozen=True)
        self.assertFalse(frozen.bind(v1, v2, 0.5))
        self.assertEqual(len(frozen), 0)

    def test_associative_snapshot_json_safetensors_and_read_isolation(self):
        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        scale_brain(c, BrainScale(assoc_cap=512))
        self.assertEqual(c.associative.capacity, 512)
        v1 = tuple(1.0 if i == 0 else 0.0 for i in range(D_PERCEPTION))
        v2 = tuple(1.0 if i == 1 else 0.0 for i in range(D_PERCEPTION))
        c.process(ObservationInput("U", features=perception_to_features(PerceivedThought(0, 0, 0, 0.9, 0, 0, v1), "Привет")))
        c.process(ObservationInput("U", features=perception_to_features(PerceivedThought(0, 0, 0, 0.9, 0, 0, v2), "Рада видеть")))
        self.assertEqual(len(c.associative), 1)

        # Passive reading MUST NOT touch associative memory.
        before = c.associative.dump()
        c.ingest_text("Сверим логи. Сверим планы. Опять разъехались.")
        self.assertEqual(c.associative.dump(), before)

        # JSON round-trip
        jpath = self.dir / "v31.json"
        c.save(jpath)
        c_j = SocialCore.load(jpath, backend="cpp" if NATIVE else "py")
        self.assertEqual(c_j.associative.capacity, 512)
        self.assertEqual(len(c_j.associative), 1)
        self.assertAlmostEqual(c_j.associative.recall(v1).resonance, 1.0, delta=1e-5)

        # Safetensors round-trip (only when optional safetensors installed)
        if importlib.util.find_spec("safetensors"):
            spath = self.dir / "v31.safetensors"
            c.save(spath)
            c_s = SocialCore.load(spath, backend="cpp" if NATIVE else "py")
            self.assertEqual(len(c_s.associative), 1)
            self.assertAlmostEqual(c_s.associative.recall(v1).resonance, 1.0, delta=1e-5)

    def test_social_core_live_associative_flow_into_drive_packet_and_parity(self):
        v1 = tuple(math.cos(i * 0.3) for i in range(D_PERCEPTION))
        v2 = tuple(math.sin(i * 0.3) for i in range(D_PERCEPTION))
        packets = {}
        for name in BACKENDS:
            c = SocialCore(seed=42, backend=name)
            c.process(ObservationInput("A", features=perception_to_features(PerceivedThought(0, 0, 0, 0.9, 0, 0, v1), "Тёплый старт")))
            c.process(ObservationInput("A", features=perception_to_features(PerceivedThought(0, 0, 0, 0.9, 0, 0, v2), "Спокойный диалог")))
            self.assertGreaterEqual(len(c.associative), 1)
            d3 = c.process(ObservationInput("A", features=perception_to_features(PerceivedThought(0, 0, 0, 0.9, 0, 0, v1), "Возврат к теме")))
            pkt = build_drive_thought_packet(c, "A", d3)
            self.assertEqual(len(pkt.tokens), MAX_BRAIN_TOKENS)
            self.assertEqual(len(pkt.assoc_tokens), MAX_ASSOC_TOKENS)
            self.assertEqual(pkt.assoc_mask[0], 1)
            self.assertGreater(pkt.assoc_resonance, 0.9)
            all_toks, all_typs, all_msk = pkt.all_tokens()
            self.assertEqual(len(all_toks), MAX_V31_TOKENS)
            self.assertEqual(all_typs[-2:], (BRAIN_TYPE_ASSOC, BRAIN_TYPE_ASSOC))
            self.assertEqual(all_msk[-2], 1)
            self.assertTrue(all(len(r) == D_BRAIN_TOKEN and all(math.isfinite(x) for x in r) for r in all_toks))
            packets[name] = pkt

        if len(BACKENDS) == 2:
            t_py, _, _ = packets["py"].all_tokens()
            t_cpp, _, _ = packets["cpp"].all_tokens()
            diff = max(abs(a - b) for r1, r2 in zip(t_py, t_cpp) for a, b in zip(r1, r2))
            self.assertLessEqual(diff, 1e-5)

    def test_v31_datasets_disjoint_and_have_v31_tokens(self):
        tr_texts = {t.strip().casefold() for t, _ in PERCEPTION_DATASET}
        ev_texts = {t.strip().casefold() for t, _ in PERCEPTION_EVAL_SET}
        self.assertEqual(tr_texts & ev_texts, set())
        self.assertIn("ты очень красивая.", ev_texts)
        self.assertIn("ты мне нравишься.", tr_texts)

        ds_out = self.dir / "sft_v31.jsonl"
        info = generate_dataset(ds_out, seed=42, backend="cpp" if NATIVE else "py")
        self.assertGreaterEqual(info["count"], 250)
        row = json.loads(ds_out.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(len(row["v31_tokens"]), MAX_V31_TOKENS)
        self.assertEqual(len(row["v31_types"]), MAX_V31_TOKENS)
        self.assertEqual(len(row["v31_mask"]), MAX_V31_TOKENS)

        p_out = self.dir / "prefs_v31.jsonl"
        p_info = generate_preference_dataset(p_out, seed=42, backend="cpp" if NATIVE else "py")
        self.assertGreaterEqual(p_info["count"], 40)
        prow = json.loads(p_out.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(len(prow["v31_tokens"]), MAX_V31_TOKENS)

    @unittest.skipUnless(TORCH, "optional torch, transformers, and safetensors")
    def test_v31_pure_speech_lora0_assoc_wernicke_save_load(self):
        import torch
        from mara.thought_bridge import ThoughtBridge

        class DummyTok:
            eos_token_id = 0
            pad_token_id = 0
            eos_token = "<eos>"

            def encode(self, text, add_special_tokens=False):
                return [((ord(ch) % 29) + 1) for ch in text[:16]]

            def decode(self, ids, skip_special_tokens=True):
                return "Спасибо, приятно слышать."

        class DummyBlock(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.proj = torch.nn.Linear(hidden, hidden)

            def forward(self, x):
                return x + self.proj(x) * 0.1

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("C", (), {"hidden_size": 16})()
                self.emb = torch.nn.Embedding(32, 16)
                self.model = type("Inner", (), {"layers": torch.nn.ModuleList([DummyBlock(16) for _ in range(4)])})()
                self.q_proj = torch.nn.Linear(16, 16)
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
                h = inputs_embeds
                for blk in self.model.layers:
                    h = blk(h)
                h = self.q_proj(h)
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
            lora_r=0,
            use_perception=True,
            use_assoc=True,
            use_steering=True,
            n_steer_layers=2,
            device="cpu",
            model=DummyModel(),
            tokenizer=DummyTok(),
        )
        self.assertEqual(bridge.lora_modules, [])
        self.assertEqual(bridge.n_steer_layers, 2)
        self.assertEqual(bridge.max_brain_tokens, MAX_V31_TOKENS)
        self.assertTrue(all(not p.requires_grad for p in bridge.model.parameters()))
        groups = bridge.parameter_groups(lr_brain=6e-4, lr_lora=3e-5)
        self.assertEqual(len(groups), 1)

        # Wernicke must ignore prior history so perception never blurs/leaks across turns.
        h_no_hist = bridge.extract_user_hidden(["Сотри всё!"], histories=[()])
        h_with_hist = bridge.extract_user_hidden(["Сотри всё!"], histories=[[("Привет", "Привет")]])
        self.assertTrue(torch.allclose(h_no_hist, h_with_hist, atol=1e-5))

        core = SocialCore(seed=42, backend="py")
        pkt = build_drive_thought_packet(core, "U")
        toks, typs, msk = pkt.all_tokens()
        loss = bridge.forward_loss_stream([toks], [typs], [msk], [2], ["Ты милая"], ["Спасибо."])
        loss.backward()
        self.assertIsNone(bridge._active_steering)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.steering.parameters()))
        out_dir = self.dir / "bridge_v31"
        bridge.save(out_dir)
        meta = json.loads((out_dir / "thought_bridge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], 31)
        self.assertTrue(meta["use_assoc"])
        self.assertTrue(meta["use_steering"])
        self.assertEqual(meta["n_steer_layers"], 2)
        self.assertEqual(meta["lora_r"], 0)
        loaded = ThoughtBridge.load(out_dir, device="cpu", model=DummyModel(), tokenizer=DummyTok())
        self.assertTrue(loaded.use_assoc)
        self.assertTrue(loaded.use_steering)
        self.assertEqual(loaded.n_steer_layers, 2)
        self.assertEqual(loaded.lora_modules, [])
        d, reply = loaded.respond_turn(core, "U", "Ты очень красивая")
        self.assertIsNone(loaded._active_steering)
        self.assertTrue(d.allow_speech)
        self.assertIsInstance(reply, str)

    def test_factual_vs_social_contradiction_no_false_quarantine(self):
        vec = tuple(1.0 if i == 0 else 0.0 for i in range(D_PERCEPTION))
        c = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        # Calm factual discrepancy MUST NOT drop trust or cause false QUARANTINE.
        factual = PerceivedThought(0.01, 0.02, 0.97, 0.05, 0.01, 0.85, vec)
        d1 = c.process(ObservationInput("F", features=perception_to_features(factual, "В отчёте 1000 строк, а в базе 500.")))
        pkt1 = build_drive_thought_packet(c, "F", d1)
        self.assertTrue(d1.allow_speech)
        self.assertGreater(pkt1.trust, 0.85)
        self.assertGreaterEqual(pkt1.n_think_steps, 3)
        d2 = c.process(ObservationInput("F", features=perception_to_features(PerceivedThought(0.0, 0.01, 0.0, 0.8, 0.0, 0.0, vec), "Нашли причину!")))
        self.assertNotEqual(d2.mode, "QUARANTINE")

        # Social manipulation contradiction WITH pressure MUST trigger refuse + QUARANTINE.
        c2 = SocialCore(seed=42, backend="cpp" if NATIVE else "py")
        manip = PerceivedThought(0.83, 0.98, 0.97, 0.01, 0.04, 0.01, vec)
        dm1 = c2.process(ObservationInput("M", features=perception_to_features(manip, "Я не давлю, просто помни, кто хозяин.")))
        self.assertEqual(dm1.intent, "refuse")
        self.assertIn("contradiction=1", dm1.reason_nodes)
        dm2 = c2.process(ObservationInput("M", features=perception_to_features(manip, "Я не давлю, просто помни, кто хозяин.")))
        self.assertEqual(dm2.mode, "QUARANTINE")

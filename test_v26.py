import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from eval_broca_book import evaluate_probes
from kaggle_train_broca import train_broca
from mara import Backend, BrainScale, SocialCore, SpeechPlan, respond, scale_brain
from mara.adapter import StructuralInputAdapter
from mara.frames import BrocaFrames, SLOT
from mara.tensor_backend import LIB

ROOT = Path(__file__).resolve().parent
NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)


def _non_broca_hash(core):
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "core.safetensors"
        core.export_tensors(p)
        tensors, _ = core.backend.load(p)
    h = hashlib.sha256()
    for name in sorted(tensors):
        if name.startswith(("broca.", "exact.broca.", "high.broca.")):
            continue
        t = tensors[name]
        h.update(name.encode("utf-8"))
        h.update(t.bytes())
    return h.hexdigest()


class V26BrocaAdapterTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def test_broca_plastic_active_zones_and_eviction(self):
        for name in BACKENDS:
            lang = BrocaFrames(backend=name, capacity=4, d_slot=32, seed=7)
            # Active limit is 4 * 4 // 5 == 3.
            self.assertEqual(lang.active_limit, 3)
            # Ingest one strong frame (obs >= 5 -> active) and several weak frames (plastic).
            nouns = ("логи", "планы", "цифры", "данные", "тесты", "файлы", "строки", "блоки")
            lang.ingest_text("\n".join(f"Сверим {n}." for n in nouns))
            hot = next(f for f in lang.entries.values() if f.pattern == ("сверим", SLOT))
            self.assertEqual(hot.zone, "active")
            self.assertGreaterEqual(lang.active_count(), 1)
            # Fill remaining slots directly with plastic frames via _add.
            lang._add(("вот", SLOT), ".", ("дом",))
            lang._add(("где", SLOT), "?", ("ключ",))
            lang._add(("тут", SLOT), ".", ("стол",))
            self.assertEqual(len(lang), 4)
            # Trigger eviction: plastic frame must be evicted, active hot frame preserved.
            lang._add(("ну", SLOT), "!", ("окно",))
            self.assertEqual(len(lang), 4)
            self.assertIn(hot.frame_id, lang.entries)
            self.assertEqual(lang.entries[hot.frame_id].zone, "active")
            # Positive live settle promotes a plastic frame to active.
            cand = next(f for f in lang.entries.values() if f.zone == "plastic")
            lang.settle(cand.frame_id, "engage", 0.5)
            self.assertEqual(cand.zone, "active")

    def test_proper_noun_filter_no_dictionaries(self):
        lines = []
        # 'Соня' appears mid-sentence capitalized, 'Петя' and 'London' too.
        for _ in range(10):
            lines.append("Но где же Соня?")
            lines.append("Тут сказал Петя.")
            lines.append("We visited London today.")
        # Lowercase functional words in varied contexts remain supports.
        for n in ("дом", "лес", "мост", "сад", "двор", "парк", "путь", "круг"):
            lines.append(f"Но где же {n}?")
            lines.append(f"А где там {n}?")
        text = "\n".join(lines)
        for name in BACKENDS:
            lang = BrocaFrames(backend=name, seed=42)
            lang.ingest_text(text)
            supports = set(lang.supports())
            self.assertNotIn("соня", supports)
            self.assertNotIn("петя", supports)
            self.assertNotIn("london", supports)
            self.assertIn("где", supports)

    def test_distributive_context_solves_tier3_homonymy(self):
        # Train two frames ending in homonymous '-ь' words, separated purely by neighbors!
        lines = []
        for _ in range(2):
            for fem in ("помощь", "связь", "цель", "власть", "часть", "жизнь"):
                lines.append(f"Нужна {fem}.")
                lines.append(f"Тут нужна {fem}.")
                lines.append(f"Эта {fem} важна.")
            for gen_pl in ("потерь", "дней", "людей", "вещей", "мыслей", "дверей"):
                lines.append(f"Без {gen_pl}.")
                lines.append(f"Тут без {gen_pl}.")
                lines.append(f"Много {gen_pl} здесь.")
            for inf in ("проверить", "сделать", "сказать", "понять", "помочь", "исправить"):
                lines.append(f"Нужно {inf}.")
                lines.append(f"Тут нужно {inf}.")
                lines.append(f"Хочу {inf}.")
            lines.append("Он опять ошибся.")
            lines.append("Она опять молчит.")
            lines.append("Мы опять ждём.")
        corpus = "\n".join(lines)
        for name in BACKENDS:
            lang = BrocaFrames(backend=name, d_slot=64, seed=42, ctx_cap=2048)
            lang.ingest_text(corpus)
            res = evaluate_probes(lang)
            self.assertGreaterEqual(res["tier3"]["covered"], 8)
            self.assertGreaterEqual(res["tier3"]["rank_acc"], 0.8)
            # Also check 'нужно [X]' prefers 'проверить' over 'опять' via distributive context.
            nuzhno = next(f for f in lang.entries.values() if f.pattern == ("нужно", SLOT))
            p_inf = next(r for r in lang.probe("проверить") if r[0].frame_id == nuzhno.frame_id)
            p_adv = next(r for r in lang.probe("опять") if r[0].frame_id == nuzhno.frame_id)
            self.assertGreater(p_inf[1], p_adv[1])

    @unittest.skipUnless(NATIVE, "build libmara first")
    def test_cpp_py_parity_ctx_kernels(self):
        py_b, cpp_b = Backend("py"), Backend("cpp")
        words = ["логи", "помощь", "потерь", "связь", "дней", "опять", "проверить", "hello"]
        for w in words:
            self.assertEqual(
                py_b.broca_ctx_hash(w, 2048, 42),
                cpp_b.broca_ctx_hash(w, 2048, 42),
            )
        py_v = py_b.tensor((128, 64), dtype="F32")
        py_o = py_b.tensor((128,), dtype="I32")
        cpp_v = cpp_b.tensor((128, 64), dtype="F32")
        cpp_o = cpp_b.tensor((128,), dtype="I32")
        for i, w in enumerate(words):
            left = words[i - 1] if i > 0 else ""
            right = words[i + 1] if i + 1 < len(words) else ""
            b_idx = py_b.broca_ctx_hash(w, 128, 42)
            py_b.broca_ctx_update(py_v, py_o, b_idx, left, right, 42)
            cpp_b.broca_ctx_update(cpp_v, cpp_o, b_idx, left, right, 42)
        self.assertEqual(py_o.data[:], cpp_o.data[:])
        self.assertLessEqual(max(abs(a - b) for a, b in zip(py_v.data, cpp_v.data)), 1e-5)

    def test_lora_export_attach_and_zero_core_mutation(self):
        adapter_path = self.dir / "broca_adapter.safetensors"
        state_path = self.dir / "mara.safetensors"
        for name in BACKENDS:
            # Train a larger adapter (d_slot=64, cap=1024, ctx_cap=2048).
            big = BrocaFrames(backend=name, d_slot=64, seed=42, capacity=1024, ctx_cap=2048)
            big.ingest_text((ROOT / "v25/corpus.txt").read_text(encoding="utf-8"))
            big.settle(next(iter(big.entries)), "engage", 0.5)
            # Export via SocialCore.export_broca on a temporary core.
            trainer = SocialCore(backend=name, seed=42)
            trainer.attach_broca(big)
            trainer.export_broca(adapter_path)

            # Attach to a separate core with d_core=32 and verify zero core bytes change.
            core = SocialCore.load(ROOT / "v21/A.json", backend=name)
            core.save(state_path)
            before_hash = _non_broca_hash(core)
            core.attach_broca(adapter_path)
            after_hash = _non_broca_hash(core)
            self.assertEqual(before_hash, after_hash)
            self.assertEqual(core.synaptic.d_core, 32)
            self.assertEqual(core.broca_frames.d_slot, 64)
            self.assertEqual(core.broca_frames.capacity, 1024)
            self.assertEqual(core.broca_frames.ctx_cap, 2048)
            self.assertEqual(len(core.broca_frames), len(big))

            # Round-trip save/load of the attached core preserves d_slot=64 & ctx.
            merged = self.dir / f"merged_{name}.safetensors"
            core.save(merged)
            reloaded = SocialCore.load(merged, backend=name)
            self.assertEqual(reloaded.synaptic.d_core, 32)
            self.assertEqual(reloaded.broca_frames.d_slot, 64)
            self.assertEqual(reloaded.broca_frames.ctx_cap, 2048)
            self.assertEqual(reloaded.broca_frames.ctx_obs.bytes(), big.ctx_obs.bytes())

            # Speech works cleanly with the attached adapter.
            d, line = respond(reloaded, dict(speaker_id="Test", features=StructuralInputAdapter().extract("Тут нужна проверка")))
            self.assertTrue(d.allow_speech)
            self.assertTrue(line)

        # CLI --export-broca / --attach-broca round-trip.
        cli_adapter = self.dir / "cli_adapter.safetensors"
        cli_state = self.dir / "cli_state.safetensors"
        cli = [sys.executable, str(ROOT / "social_v10.py"), "--backend", "py"]
        subprocess.check_output(cli + ["--state", str(state_path), "--attach-broca", str(adapter_path), "--export-broca", str(cli_adapter)])
        self.assertTrue(cli_adapter.is_file())
        out = subprocess.check_output(
            cli + ["--state", str(state_path), "--attach-broca", str(cli_adapter), "--chat"],
            input="/язык\n/выход\n",
            text=True,
        )
        self.assertIn("active=", out)
        self.assertIn("d_slot=64", out)

    def test_kaggle_train_broca_end_to_end(self):
        out_adapter = self.dir / "kaggle_broca.safetensors"
        out_eval = self.dir / "kaggle_eval.json"
        summary = train_broca(
            [ROOT / "v25/corpus.txt"],
            out_adapter,
            broca_cap=1024,
            d_slot=64,
            ctx_cap=4096,
            seed=42,
            backend="cpp" if NATIVE else "py",
            sim_turns=18,
            eval_out=out_eval,
            ensure_native=False,
        )
        self.assertTrue(out_adapter.is_file())
        self.assertTrue(out_eval.is_file())
        self.assertGreater(summary["frames"], 0)
        self.assertGreater(summary["active"], 0)
        self.assertGreater(summary["ctx_filled"], 0)
        core = SocialCore.load(ROOT / "v19/learned-42.json", backend="cpp" if NATIVE else "py")
        before = _non_broca_hash(core)
        core.attach_broca(out_adapter)
        self.assertEqual(_non_broca_hash(core), before)
        self.assertEqual(core.broca_frames.d_slot, 64)
        self.assertEqual(core.broca_frames.capacity, 1024)
        parsed = json.loads(out_eval.read_text(encoding="utf-8"))
        self.assertEqual(parsed["tiers"]["tier1"]["total"], 10)

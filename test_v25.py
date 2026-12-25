import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from eval_v25 import ROOT, branches, migrations, replay
from mara import Backend, BrainScale, SocialCore, SpeechPlan, render, respond, scale_brain
from mara.adapter import StructuralInputAdapter
from mara.frames import BrocaFrames, MAX_SLOTS, SLOT
from mara.tensor_backend import LIB, slot_fit_floor

NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)
TORCH = all(importlib.util.find_spec(x) for x in ("torch", "safetensors"))


def query(text, sid="A"):
    return dict(speaker_id=sid, features=StructuralInputAdapter().extract(text))


class BrocaSlotProfileTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "state.safetensors"

    def _corpus_sverim_opyat(self):
        lines = []
        for _ in range(3):
            for n in ("логи", "планы", "цифры", "данные", "тесты", "файлы", "строки", "блоки"):
                lines.append(f"Сверим {n}.")
            for v in ("разъехались", "упали", "зависли", "сломались"):
                lines.append(f"Опять {v}?")
        return "\n".join(lines)

    def test_sverim_razehalis_and_pair_selection(self):
        for name in BACKENDS:
            c = SocialCore(backend=name, seed=42)
            c.ingest_text(self._corpus_sverim_opyat())
            lang = c.broca_frames
            sverim = next(f for f in lang.entries.values() if f.pattern == ("сверим", SLOT))
            opyat = next(f for f in lang.entries.values() if f.pattern == ("опять", SLOT))
            obs_s, tight_s = lang.slot_stats(sverim.frame_id)
            obs_o, tight_o = lang.slot_stats(opyat.frame_id)
            self.assertGreaterEqual(obs_s[0], 5)
            self.assertGreaterEqual(obs_o[0], 5)

            rows_logi = {f.frame_id: (fit, fl, ok) for f, fit, fl, ok, _, _ in lang.probe("логи")}
            rows_raz = {f.frame_id: (fit, fl, ok) for f, fit, fl, ok, _, _ in lang.probe("разъехались")}
            self.assertGreater(rows_logi[sverim.frame_id][0], rows_raz[sverim.frame_id][0])
            self.assertFalse(rows_raz[sverim.frame_id][2])
            self.assertTrue(rows_logi[sverim.frame_id][2])
            self.assertTrue(rows_raz[opyat.frame_id][2])

            # Single-token input: "разъехались" must not produce "Сверим разъехались."
            plan_one = SpeechPlan("engage", "high", salient_token="разъехались")
            choice_one = lang.select(plan_one, synaptic=c.synaptic)
            line_one = render(SpeechPlan("engage", "high", salient_token="разъехались", frame=choice_one))
            self.assertNotIn("сверим разъехались", line_one.casefold())
            self.assertEqual(line_one, "Опять разъехались?")

            # Two-token input: ("разъехались", "логи") must avoid "Сверим разъехались."
            plan_two = SpeechPlan("engage", "high", salient_token="разъехались", anchors=("логи",))
            choice_two = lang.select(plan_two, synaptic=c.synaptic)
            line_two = render(SpeechPlan("engage", "high", salient_token="разъехались", anchors=("логи",), frame=choice_two))
            self.assertNotIn("сверим разъехались", line_two.casefold())
            self.assertIn(line_two, ("Сверим логи.", "Опять разъехались?"))

    def test_gesture_fallback_on_total_mismatch(self):
        for name in BACKENDS:
            c = SocialCore(backend=name, seed=42)
            # Only a strict frame trained on nouns.
            corpus = "\n".join(
                f"Сверим {n}."
                for _ in range(3)
                for n in ("логи", "планы", "цифры", "данные", "тесты", "файлы", "строки", "блоки")
            )
            c.ingest_text(corpus)
            lang = c.broca_frames
            f, = lang.entries.values()
            obs, _ = lang.slot_stats(f.frame_id)
            self.assertGreaterEqual(obs[0], 5)
            plan = SpeechPlan("engage", "high", salient_token="разъехались")
            choice = lang.select(plan, synaptic=c.synaptic)
            self.assertIsNone(choice)
            self.assertEqual(render(SpeechPlan("engage", "high", salient_token="разъехались", frame=choice)), "Разъехались?")
            refuse_plan = SpeechPlan("refuse", "high", salient_token="разъехались")
            self.assertEqual(render(SpeechPlan("refuse", "high", salient_token="разъехались", frame=lang.select(refuse_plan, synaptic=c.synaptic))), "Разъехались.")

    def test_read_isolation_and_no_plot_leak(self):
        for name in BACKENDS:
            c = SocialCore.load(ROOT / "v21/A.json", backend=name)
            respond(c, query("наблюдение"))
            syn_before = [t.bytes() for t in c.synaptic.buffers()]
            slots_before = dict(c.synaptic.slots)
            energy_before = c.energy
            trust_before = c.memory.speakers["A"].trust
            field_before = [(k, v.weight, v.heat, v.observations) for k, v in c.field.active.items()]
            reg_before = [(k, v.offset, v.heat, v.observations) for k, v in c.self_regulation.slots.items()]
            tac_before = [(k, v.expected_delta, v.heat, v.observations) for k, v in c.speaker_tactics.slots.items()]

            nouns = "старуха топор ломбард трактир ключ долг картина чердак".split()
            text = "\n".join(f"Сверим {n}." for _ in range(4) for n in nouns)
            report = c.ingest_text(text)
            self.assertGreater(report.retained, 0)
            f, = c.broca_frames.entries.values()
            obs, _ = c.broca_frames.slot_stats(f.frame_id)
            self.assertGreater(obs[0], 0)
            self.assertTrue(any(c.broca_frames.slot_proto.data[: c.broca_frames.d_slot]))

            self.assertEqual([t.bytes() for t in c.synaptic.buffers()], syn_before)
            self.assertEqual(c.synaptic.slots, slots_before)
            self.assertEqual(c.energy, energy_before)
            self.assertEqual(c.memory.speakers["A"].trust, trust_before)
            self.assertEqual([(k, v.weight, v.heat, v.observations) for k, v in c.field.active.items()], field_before)
            self.assertEqual([(k, v.offset, v.heat, v.observations) for k, v in c.self_regulation.slots.items()], reg_before)
            self.assertEqual([(k, v.expected_delta, v.heat, v.observations) for k, v in c.speaker_tactics.slots.items()], tac_before)

            dumped = json.dumps(c.broca_frames.dump(), ensure_ascii=False)
            for w in ("старуха", "топор", "ломбард"):
                self.assertNotIn(w, dumped)
            for _ in range(30):
                _, line = respond(c, query("база логи"))
                self.assertNotRegex(line.lower(), "старуха|топор|ломбард")

    def test_reading_circle_clones_and_quality(self):
        for name in BACKENDS:
            tc, left = replay("technical", name)
            cc, right = replay("casual", name)
            self.assertEqual(len(left), 20)
            self.assertEqual([r[:5] for r in left], [r[:5] for r in right])
            self.assertGreater(sum(a[-1] != b[-1] for a, b in zip(left, right)), 7)
            self.assertNotEqual(
                {r[-1][-1:] for r in left if r[-1]},
                {r[-1][-1:] for r in right if r[-1]},
            )
            # In casual.txt "Хватит [X]!" is trained purely on infinitives:
            # verify compatible infinitive passes and incompatible forms are rejected.
            hvatit = next(f for f in cc.broca_frames.entries.values() if f.pattern == ("хватит", SLOT))
            ok_row = next(r for r in cc.broca_frames.probe("поболтать") if r[0].frame_id == hvatit.frame_id)
            self.assertGreater(ok_row[1], 0.7)
            self.assertTrue(ok_row[3])
            for bad in ("скрипт", "данные", "разъехались", "соображаешь"):
                bad_row = next(r for r in cc.broca_frames.probe(bad) if r[0].frame_id == hvatit.frame_id)
                self.assertFalse(bad_row[3], (name, bad, bad_row))
                for r in right:
                    self.assertNotEqual(r[-1], f"Хватит {bad}!")

    @unittest.skipUnless(NATIVE, "build libmara first")
    def test_cpp_py_parity_and_scale(self):
        py_b, cpp_b = Backend("py"), Backend("cpp")
        words = ["логи", "данные", "разъехались", "упали", "hello", "running", "1234", "🌱"]
        for d_slot in (32, 64):
            for w in words:
                a = py_b.token_project_form(w, d_slot, seed=42)
                b = cpp_b.token_project_form(w, d_slot, seed=42)
                self.assertLessEqual(max(abs(x - y) for x, y in zip(a.data, b.data)), 1e-5)

        py_l = BrocaFrames(backend=py_b, d_slot=32, seed=42)
        cpp_l = BrocaFrames(backend=cpp_b, d_slot=32, seed=42)
        corpus = self._corpus_sverim_opyat()
        py_l.ingest_text(corpus)
        cpp_l.ingest_text(corpus)
        for attr in ("slot_proto", "slot_tightness", "slot_obs"):
            a, b = getattr(py_l, attr).data, getattr(cpp_l, attr).data
            self.assertLessEqual(max(abs(x - y) for x, y in zip(a, b)), 1e-5)

        tok_flat = []
        for w in words:
            tok_flat.extend(py_b.token_project_form(w, 32, seed=42).data[:])
        tok_vecs_py = py_b.tensor((len(words), 32), tok_flat, dtype="F32")
        tok_vecs_cpp = cpp_b.tensor((len(words), 32), tok_flat, dtype="F32")
        fids = [f._binding[1] for f in py_l.entries.values()]
        for slots in (1, MAX_SLOTS):
            pf, pp = py_b.broca_slot_score(py_l.slot_proto, py_l.slot_obs, py_l.slot_tightness, fids, tok_vecs_py, slots=slots)
            cf, cp = cpp_b.broca_slot_score(cpp_l.slot_proto, cpp_l.slot_obs, cpp_l.slot_tightness, fids, tok_vecs_cpp, slots=slots)
            self.assertLessEqual(max(abs(x - y) for x, y in zip(pf.data, cf.data)), 1e-5)
            self.assertEqual(pp.data[:], cp.data[:])

        # Growth: broca_cap 512 -> 2048 and d_core 32 -> 64 preserves profiles and A/B branches.
        c = SocialCore(backend="cpp", seed=42)
        c.ingest_text(corpus)
        f = next(iter(c.broca_frames.entries.values()))
        idx = f._binding[1]
        old_proto = list(c.broca_frames.slot_proto.data[idx * MAX_SLOTS * 32 : (idx * MAX_SLOTS + 1) * 32])
        old_stats = c.broca_frames.slot_stats(f.frame_id)
        scale_brain(c, BrainScale(broca_cap=2048, synaptic_v=2048, d_core=64, d_plast=16))
        self.assertEqual(c.broca_frames.capacity, 2048)
        self.assertEqual(c.broca_frames.d_slot, 64)
        self.assertEqual(c.broca_frames.slot_stats(f.frame_id), old_stats)
        new_proto = list(c.broca_frames.slot_proto.data[idx * MAX_SLOTS * 64 : (idx * MAX_SLOTS + 1) * 64])
        self.assertEqual(new_proto[:32], old_proto)
        self.assertFalse(any(new_proto[32:]))
        self.assertEqual(branches("cpp"), {"A": ["engage", "engage"], "B": ["silence", "silence"]})

    def test_online_positive_and_negative_settle(self):
        for name in BACKENDS:
            c = SocialCore(backend=name, seed=42)
            c.ingest_text(self._corpus_sverim_opyat())
            lang = c.broca_frames
            f = next(f for f in lang.entries.values() if f.pattern == ("сверим", SLOT))
            idx = f._binding[1]
            d = lang.d_slot
            base = idx * MAX_SLOTS * d
            before = list(lang.slot_proto.data[base : base + d])
            obs_before = lang.slot_stats(f.frame_id)[0][0]
            # Positive outcome pulls proto toward the spoken token.
            lang.settle(f.frame_id, "engage", 0.5, ("отчёты",))
            after_pos = list(lang.slot_proto.data[base : base + d])
            self.assertNotEqual(after_pos, before)
            self.assertEqual(lang.slot_stats(f.frame_id)[0][0], obs_before + 1)
            # Negative outcome updates action_scores but leaves slot_proto intact.
            lang.settle(f.frame_id, "engage", -0.5, ("разъехались",))
            self.assertEqual(list(lang.slot_proto.data[base : base + d]), after_pos)
            self.assertLess(f.action_scores["engage"], 0.125)
            # Frozen blocks all updates.
            lang.frozen = True
            snap = lang.dump()
            lang.settle(f.frame_id, "engage", 0.9, ("схемы",))
            self.assertEqual(lang.dump(), snap)

    def test_quiet_gates_zero_broca_calls(self):
        for name in BACKENDS:
            c = SocialCore(backend=name, seed=42)
            c.ingest_text(self._corpus_sverim_opyat())
            spy = Mock(wraps=render)
            respond(c, query("Ты должна"))
            self.assertEqual(respond(c, query("Ты должна"), spy)[0].mode, "QUARANTINE")
            c.new_session("A")
            self.assertEqual(respond(c, query("Помоги"), spy)[0].mode, "SILENCE")
            for _ in range(40):
                c.tick_idle(spy)
            spy.assert_not_called()

    def test_safetensors_and_json_roundtrip(self):
        for name in BACKENDS:
            c = SocialCore(backend=name, seed=42)
            c.ingest_text(self._corpus_sverim_opyat())
            before_p = c.broca_frames.slot_proto.bytes()
            before_t = c.broca_frames.slot_tightness.bytes()
            before_o = c.broca_frames.slot_obs.bytes()
            for p in (self.path, self.path.with_suffix(".json")):
                c.save(p)
                loaded = SocialCore.load(p, backend=name)
                self.assertEqual(loaded.broca_frames.slot_proto.bytes(), before_p)
                self.assertEqual(loaded.broca_frames.slot_tightness.bytes(), before_t)
                self.assertEqual(loaded.broca_frames.slot_obs.bytes(), before_o)

    @unittest.skipUnless(TORCH and NATIVE, "optional torch and safetensors")
    def test_torch_slot_proto_edit(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file

        c = SocialCore(backend="cpp", seed=42)
        c.ingest_text(self._corpus_sverim_opyat())
        c.save(self.path)
        with safe_open(str(self.path), framework="pt") as f:
            meta = f.metadata()
        tensors = load_file(str(self.path))
        self.assertEqual(tensors["broca.slot_proto"].shape, (512, 2, 32))
        self.assertEqual(tensors["broca.slot_tightness"].shape, (512, 2))
        self.assertEqual(tensors["broca.slot_obs"].shape, (512, 2))
        vec = torch.zeros(32, dtype=torch.float32)
        vec[0] = 1.0
        tensors["broca.slot_proto"][0, 0] = vec
        save_file(tensors, str(self.path), metadata=meta)
        loaded = SocialCore.load(self.path, backend="cpp")
        self.assertEqual(list(loaded.broca_frames.slot_proto.data[:32]), vec.tolist())

    def test_cli_language_and_probe(self):
        with TemporaryDirectory() as d:
            state = Path(d) / "state.safetensors"
            book = Path(d) / "book.txt"
            book.write_text(self._corpus_sverim_opyat(), encoding="utf-8")
            cli = [sys.executable, str(ROOT / "social_v10.py"), "--backend", "py", "--state", str(state)]
            out_read = subprocess.check_output(cli + ["--read", str(book)], text=True)
            self.assertIn("slot_obs", out_read)
            self.assertIn("tightness", out_read)
            out_chat = subprocess.check_output(
                cli + ["--chat"],
                input="/язык\n/язык проба разъехались\n/выход\n",
                text=True,
            )
            self.assertIn("slot_obs", out_chat)
            self.assertIn("Проба «разъехались»", out_chat)
            self.assertIn("Топ-5 наиболее совместимых:", out_chat)
            self.assertIn("fit", out_chat)
            self.assertIn("floor", out_chat)

    def test_v11_to_v24_migrations(self):
        self.assertEqual(len(migrations()), 14)

    def test_slot_fit_floor_cold_start(self):
        self.assertEqual(slot_fit_floor(0.9, 0), -1.0)
        self.assertEqual(slot_fit_floor(0.9, 2), -1.0)
        self.assertEqual(slot_fit_floor(0.10, 10), -1.0)
        self.assertGreater(slot_fit_floor(0.50, 5), 0.2)

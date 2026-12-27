import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import build_v34_1_notebook as notebook
import diagnose_v34_1 as d


class DiagnosticsTests(unittest.TestCase):
    def test_bundle(self):
        doc = json.loads((notebook.ROOT / "kaggle_diagnostics_v34_1.ipynb").read_text())
        self.assertEqual(doc, notebook.build())
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")

    def test_training_routes(self):
        import subprocess
        import sys
        cells = notebook.build()["cells"]
        env = dict(subprocess=subprocess, sys=sys, work=Path("/kaggle/working"), locate=lambda *args: None)
        exec("".join(cells[1]["source"]), env)
        with patch("subprocess.run") as call, patch("importlib.util.find_spec", return_value=True):
            for ready, count in ((False, 2), (True, 0)):
                env.update(REPO=Path("/tmp/mara"), locate=lambda *args: Path(args[1]) if ready else None)
                call.reset_mock()
                for cell in cells[3:5]:
                    exec("".join(cell["source"]), env)
                self.assertEqual(call.call_count, count)
                if not ready:
                    self.assertIn("--resume", call.call_args_list[0].args[0])
                    self.assertIn("--steer-layers", call.call_args_list[1].args[0])

    def test_habituation(self):
        rows = d.habituation()
        self.assertEqual(len(rows), 48)
        self.assertGreater(rows[11]["fam"], rows[35]["fam"])
        self.assertEqual(rows[0]["dw"], rows[36]["dw"])

    def test_mentions(self):
        self.assertEqual(d.score("В Омске.", 1, 0), "target")
        self.assertEqual(d.score("В Омске.", 1, 1), "decoy")
        self.assertEqual(d.score("Лада и Вера", 0, 0), "both")
        self.assertEqual(d.score("Владарь", 0, 0), "neither")

    def test_gate(self):
        from unittest.mock import Mock
        b = Mock()
        with patch.object(d, "observe", return_value=Mock(allow_speech=False)):
            d.ablate(b, "тест")
        b.generate.assert_not_called()
        b.model.assert_not_called()

    def test_shuffle_preserves_mask(self):
        c = d.fresh()
        pt = d.PerceivedThought(0, 0, 0, .8, 0, 0, (1.,)*d.D_PERCEPTION)
        v = d.observe(c, "Поговорим про новый план", pt)
        packet = d.build_drive_thought_packet(c, d.SID, v)
        other = d.shuffled(packet)
        self.assertEqual(packet.all_tokens()[1:], other.all_tokens()[1:])
        self.assertCountEqual(packet.all_tokens()[0], other.all_tokens()[0])
        self.assertNotEqual(packet.tokens, other.tokens)

    @unittest.skipUnless(importlib.util.find_spec("torch") and
                         importlib.util.find_spec("safetensors"), "optional native voice")
    def test_native(self):
        import torch
        from mara.voice_lm import MaraVoiceConfig, create_mara_voice_lm
        from mara.voice_tokenizer import MaraByteTokenizer
        from mara.thought_bridge import ThoughtBridge
        torch.manual_seed(42)
        with d.TemporaryDirectory() as tmp:
            voice, path = Path(tmp)/"voice", Path(tmp)/"bridge"
            tok = MaraByteTokenizer.train_from_texts(["Привет, Мара!"], vocab_size=300, min_freq=1)
            model = create_mara_voice_lm(MaraVoiceConfig.tiny(vocab_size=tok.vocab_size))
            model.save_pretrained(voice)
            tok.save(voice / "mara_tokenizer.json")
            ThoughtBridge(str(voice), mode="drive", lora_r=0, use_perception=True,
                          use_assoc=True, use_steering=True, n_steer_layers=1,
                          device="cpu").save(path)
            moved = voice.rename(Path(tmp)/"relocated")
            bridge = d.load_bridge(path, moved)
            steering = bridge.steering
            original = bridge._adapter_state()
            row = d.ablate(bridge, d.PROMPTS[0])
            self.assertIn("zero", row)
            self.assertIs(bridge.steering, steering)
            self.assertEqual(d.ablate(bridge, d.PROMPTS[0]), row)
            result = d.world(bridge, 0, sleep=True)
            signals = d.collect_signals(result)
            self.assertEqual(d.compare(signals, signals)["restart"][0]["brain_l2"], 0)
            self.assertEqual(result["stages"]["corrected"][0]["expected"], "Вера")
            json.dumps(result, allow_nan=False)
            for name, value in bridge._adapter_state().items():
                self.assertTrue(torch.equal(original[name], value))

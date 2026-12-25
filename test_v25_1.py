from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from eval_broca_book import MINI_CORPUS, evaluate_book, write_reports
from eval_v25 import ROOT, replay
from mara.frames import BrocaFrames, clean_text, phrases
from mara.lexicon import tokenize
from mara.tensor_backend import LIB

NATIVE = LIB.is_file()
BACKENDS = ("py", "cpp") if NATIVE else ("py",)


class BookHygieneTests(unittest.TestCase):
    def test_tokenizer_hyphen_and_dashes(self):
        self.assertEqual(
            tokenize("что-нибудь сделать по-человечески — это нормально"),
            ["что-нибудь", "сделать", "по-человечески", "это", "нормально"],
        )
        toks = tokenize("— Ну, как-нибудь разберёмся, — сказал он.")
        self.assertIn("как-нибудь", toks)
        for tok in toks:
            self.assertFalse(tok.startswith(("-", "—", "–")))
            self.assertFalse(tok.endswith(("-", "—", "–")))
        extracted = list(phrases("— Ну, как-нибудь разберёмся, — сказал он."))
        self.assertEqual(
            extracted,
            [
                (("ну", "как-нибудь", "разберёмся"), "."),
                (("сказал", "он"), "."),
            ],
        )

    def test_book_hygiene_soft_hyphen_and_line_wrap(self):
        raw = "пере-\nнос и пере-\r\nнос и сло\u00adво"
        self.assertEqual(clean_text(raw), "перенос и перенос и слово")
        stream = StringIO("сверим пере-\nнос.\nсверим сло\u00adво.\n" * 4)
        lang = BrocaFrames()
        report = lang.ingest_stream(stream)
        self.assertGreater(report.processed, 0)
        # Ensure wrapped word was rejoined instead of splitting into "пере" and "нос".
        tokens = {w for f in lang.entries.values() for w in f.pattern}
        self.assertNotIn("пере", tokens)
        self.assertNotIn("нос", tokens)
        # Also verify direct ingest_text path.
        lang2 = BrocaFrames()
        report2 = lang2.ingest_text("сверим пере-\nнос.\n" * 4)
        self.assertGreater(report2.processed, 0)

    def test_no_detached_nibud_in_five_voice_run(self):
        for name in BACKENDS:
            _, left = replay("technical", name)
            _, right = replay("casual", name)
            self.assertEqual(len(left), 20)
            self.assertEqual([r[:5] for r in left], [r[:5] for r in right])
            for rows in (left, right):
                for r in rows:
                    toks = tokenize(r[-1])
                    self.assertNotIn("нибудь", toks, r[-1])

    def test_eval_broca_book_selftest(self):
        with TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "report.md"
            data = evaluate_book(
                MINI_CORPUS,
                backend="cpp" if NATIVE else "py",
                caps=(512, 2048),
                slices=(0.5, 1.0),
            )
            md_path, json_path = write_reports(data, out_md)
            self.assertTrue(md_path.is_file())
            self.assertTrue(json_path.is_file())
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["runs"]), 4)
            for run in parsed["runs"]:
                self.assertTrue(run["isolation_ok"])
                self.assertEqual(run["sha256_before"], run["sha256_after"])
                self.assertEqual(run["core_match"], 20)
                self.assertEqual(run["detached_particles"], [])
                self.assertEqual(run["rare_word_leaks"], [])
                for tier_key in ("tier1", "tier2", "tier3"):
                    t = run["tiers"][tier_key]
                    self.assertEqual(t["total"], 10)
                    self.assertIn("rank_acc", t)
                    self.assertIn("gate_acc", t)
                    self.assertIn("delta_fit", t)
            self.assertGreater(parsed["runs"][-1]["tiers"]["tier1"]["covered"], 0)
            self.assertGreater(parsed["runs"][-1]["tiers"]["tier2"]["covered"], 0)

            cli_md = Path(tmp) / "cli_report.md"
            subprocess.check_output(
                [
                    sys.executable,
                    str(ROOT / "eval_broca_book.py"),
                    "--selftest",
                    "--backend",
                    "py",
                    "--caps",
                    "512",
                    "--slices",
                    "1.0",
                    "--out",
                    str(cli_md),
                ],
                text=True,
            )
            self.assertTrue(cli_md.is_file())
            self.assertTrue(cli_md.with_suffix(".json").is_file())

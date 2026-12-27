import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from build_v43_notebook import ROOT, notebook
from diagnose_v43 import fresh, evaluate
from mara.dialogue43 import Core43
from mara.expectation import Kernel, Memory
from mara.sequence import SequenceField


class ExpectationTests(TestCase):
    def test_equations(self):
        kernel = Kernel(k=2., lam=.8, gamma=2.)
        f = kernel.expect((3, 4), [Memory((1, 0), (0, 1), 2., 2.)])
        self.assertAlmostEqual(f.activations[0], .36)
        self.assertAlmostEqual(f.familiarity, 1-math.exp(-.8*.36))
        self.assertAlmostEqual(f.prediction[1], 1., places=6)
        u = kernel.compare(f, (1, 0))
        self.assertAlmostEqual(u.surprise, math.sqrt(.5), places=6)
        self.assertAlmostEqual(u.eta, .04+.61*(1-f.familiarity*(1-u.surprise)))
        w = kernel.adjust((), f, u, 0)
        for actual, expected in zip(w, (.6, .8, -.6, -.8)):
            self.assertAlmostEqual(actual, expected*.36*u.eta, places=6)

    def test_cold_and_negative(self):
        k = Kernel()
        for key in ((0., 0.), (-1., 0.)):
            f = k.expect((1., 0.), [Memory(key, (1.,), 1., 10.)])
            self.assertIsNone(f.prediction)
            self.assertEqual(f.confidence, 0.)
            self.assertIsNone(k.compare(f, (1.,)).surprise)
            self.assertEqual(k.compare(f, (1.,)).eta, k.eta_max)

    def test_conflict(self):
        report = evaluate()
        a, b = report["rivalry"].values()
        self.assertEqual(a["familiarity"], b["familiarity"])
        self.assertEqual(b["confidence"], 0.)
        self.assertGreater(a["confidence"], .99)
        self.assertAlmostEqual(report["stages"][10]["surprise"], 1.)
        self.assertGreater(report["stages"][19]["confidence"], .7)
        self.assertLess(report["stages"][19]["predicted"], 0.)
        self.assertGreater(report["stages"][-1]["predicted"], 0.)

    def test_new_fact_before_write(self):
        c = fresh()
        rows = [c.hear("Тебя зовут Ива.").measurements[0] for _ in range(8)]
        self.assertIsNone(rows[0].surprise)
        self.assertGreater(rows[-1].familiarity, .85)
        self.assertLess(rows[-1].eta, rows[1].eta)
        self.assertEqual(c.hear("Как тебя зовут?").text, "Ива")
        change = c.hear("Тебя зовут Лада.").measurements[0]
        self.assertGreater(change.surprise, .5)
        self.assertGreater(change.eta, rows[-1].eta)
        self.assertFalse(c.hear("Как тебя зовут?", "B").text)
        c.hear("Теперь тебя зовут Лада.")
        self.assertEqual(c.hear("Как тебя зовут?").text, "Лада")

    def test_energy(self):
        c = fresh()
        c.hear("Тебя зовут Лада.")
        turn = c.hear("Как тебя зовут?")
        self.assertEqual(c.familiarity("A"), turn.input_familiarity)
        self.assertAlmostEqual(turn.action_cost, .16*(1-.65*turn.input_familiarity))
        self.assertIsNone(turn.measurements[0].eta)

    def test_temporal_and_no_substitution(self):
        c = fresh()
        with patch.object(SequenceField, "compose", side_effect=AssertionError):
            for text in ["Сигнал", "Белый флаг"]*5 + ["Сигнал"]:
                previous = c.hear(text)
            last = c.hear("Красная лодка")
        self.assertGreater(last.measurements[0].surprise, previous.measurements[0].surprise)
        self.assertGreater(last.measurements[0].eta, previous.measurements[0].eta)

    def test_numeric_gate_and_round_trip(self):
        for ext in ("json", "safetensors"):
            c = fresh()
            c.sense("touch", (1.,), (1.,))
            c.sense("touch", (1.,), (-1.,))
            self.assertTrue(any(any(r.residual) for r in c.associative.semantic.rows))
            self.assertEqual(c.sense("image", (1.,))[0].confidence, 0.)
            with TemporaryDirectory() as td:
                path = Path(td)/("state."+ext)
                c.save(path)
                clone = Core43.load(path, backend="py")
                self.assertEqual(c.sense("touch", (1.,)), clone.sense("touch", (1.,)))

    def test_budget_and_freeze(self):
        c = fresh()
        c.associative.capacity = 8
        for i in range(20):
            c.sense("x", [1., i], [1.])
            self.assertLessEqual(len(c.associative.semantic.rows), 4)
        c.field.frozen = True
        before = c.associative.semantic.dump()
        c.sense("x", [1., 3.], [-1.])
        self.assertEqual(c.associative.semantic.dump(), before)

    def test_validate(self):
        for bad in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                fresh().sense("x", (bad,), (1.,))
        with self.assertRaises(ValueError):
            Kernel().expect((1.,), [Memory((1.,), (1.,), 1., 1., (1., 2.))])

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT/"kaggle_v43.ipynb").read_text(encoding="utf-8")))
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v43", "exec")

    def test_kaggle_same_kernel(self):
        # Use a separate interpreter to keep the suite's own imports intact.
        import subprocess
        import sys
        subprocess.run([sys.executable, "-c", """
import sys
from pathlib import Path
from build_v43_notebook import notebook
import diagnose_v42
old = diagnose_v42.MetabolicConfig
code = ''.join(notebook()['cells'][1]['source'])
bootstrap = 'REPO = Path.cwd()\\n' + code.split('REPO = get_code()\\n', 1)[1]
for legacy in (True, False):
    sys.modules['diagnose_v42'] = diagnose_v42
    exec(bootstrap.replace('"diagnose_v42", ', '') if legacy else bootstrap)
    assert sys.modules['mara.metabolism'].MetabolicConfig is not old
    assert ('diagnose_v42' in sys.modules) == legacy
    assert evaluate()['version'] == 43
"""], cwd=ROOT, check=True)

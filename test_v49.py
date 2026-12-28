import ast
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from build_v49_notebook import ROOT, notebook
from diagnose_v49 import CHAIN, experiment, fresh, rivalry, sample
from mara.dialogue49 import Core49, Dynamics, transitions
from mara.endogenous import integrate
from mara.semantic import Trace


class FieldTests(TestCase):
    def test_no_branch_in_integrator(self):
        nodes = ast.walk(ast.parse(inspect.getsource(integrate)))
        self.assertFalse(any(isinstance(n, (ast.If, ast.IfExp, ast.Match, ast.Compare,
                                            ast.BoolOp, ast.comprehension)) for n in nodes))

    def test_propagation(self):
        r = experiment()
        times = r["peak_times"]
        self.assertTrue(all(a < b for a,b in zip(times,times[1:])))
        self.assertGreater(r["peaks"][-1], .5)
        self.assertLess(experiment(Dynamics(spread=0.))["peaks"][-1], .05)
        self.assertLess(experiment(broken=True)["peaks"][-1], .05)

    def test_replay_no_facts_or_speech(self):
        c = fresh()
        for word in CHAIN:
            c.hear(word)
        count = c.field.encounters
        before = c.memory.speakers["A"].turns
        with patch.object(c, "hear", side_effect=AssertionError), \
             patch.object(c, "_process", side_effect=AssertionError), \
             patch.object(c, "_voice", side_effect=AssertionError):
            r = sample(c, 800)
        self.assertTrue(r["unchanged"])
        self.assertEqual((count, before), (c.field.encounters, c.memory.speakers["A"].turns))
        self.assertGreater(r["rows"][-1]["w"][-1], .1)
        self.assertGreater(r["cost"], .01)
        self.assertIsNone(c.chemistry.rpe)

    def test_controls(self):
        self.assertGreater(experiment(Dynamics(noise=0.), prompt=False)["peaks"][-1], .5)
        self.assertLess(max(experiment(Dynamics(replay=0.), prompt=False)["peaks"]), .1)
        self.assertFalse(any(experiment(Dynamics(plasticity=0.))["rows"][-1]["w"]))

    def test_conflict(self):
        self.assertEqual(rivalry("лай")["conflict"], 0.)
        self.assertGreater(rivalry("шум")["conflict"], .2)

    def test_reproducible_and_checkpointed(self):
        c = fresh(dynamics=Dynamics(noise=.03))
        for word in CHAIN:
            c.hear(word)
        c.advance(8)
        c.hear(CHAIN[0])
        c.advance(.57)
        with TemporaryDirectory() as folder:
            for suffix in (".json", ".safetensors"):
                path = Path(folder)/("brain"+suffix)
                c.save(path)
                clone = Core49.load(path, backend="py")
                self.assertEqual(clone.dump_internal(), c.dump_internal())
                self.assertEqual(clone.activity(), c.activity())
                c.advance(.5)
                for _ in range(5):
                    clone.advance(.1)
                self.assertEqual(clone.activity(), c.activity())
                self.assertEqual(clone.energy, c.energy)

    def test_new_session_and_no_cross_speaker_drive(self):
        c = fresh(dynamics=Dynamics(noise=0.))
        for sid in "AB":
            for word in CHAIN:
                c.hear(word, sid)
        c.advance(8)
        c.hear(CHAIN[0], "A")
        c.advance(1.6)
        self.assertGreater(c.activity("A")[-1]["activation"], .4)
        self.assertLess(c.activity("B")[-1]["activation"], .05)
        c.new_session("A")
        self.assertFalse(any(r["activation"] for r in c.activity("A")))

    def test_empty_then_frozen(self):
        c = fresh()
        c.advance(20)
        self.assertEqual(c.inner_cost, 0.)
        self.assertEqual(c.activity(), [])
        for word in CHAIN:
            c.hear(word)
        c.field.frozen = True
        c.advance(60)
        self.assertFalse(any(r.inner[3] for r in transitions(c.associative)))

    def test_invalid(self):
        for inner in [(1,), (0.,0.,2.,0.), (0.,0.,float("nan"),0.)]:
            with self.assertRaises(ValueError):
                Trace("A","r","key","val",1.,1.,inner=inner)
        with self.assertRaises(ValueError):
            Dynamics(noise=2.)

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT/"kaggle_v49.ipynb").read_text()))
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v49", "exec")

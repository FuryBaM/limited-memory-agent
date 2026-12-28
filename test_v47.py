import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from build_v47_notebook import ROOT, notebook
from diagnose_v47 import fresh, make_core, reversal, stream
from mara.dialogue46 import Core46
from mara.dialogue47 import Core47
from mara.homeostasis import Homeostasis
from mara.sequence import NEXT


class HomeostasisTests(TestCase):
    def test_prediction_error_is_not_reward(self):
        core = fresh()
        core.sense("sensor", [1], [1])
        core.sense("sensor", [1], [-1])
        state = core.chemistry
        self.assertGreater(state.noradrenaline, 0.)
        self.assertGreater(state.acetylcholine, 0.)
        self.assertEqual(state.dopamine, 0.)
        self.assertIsNone(state.rpe)
        before = replace(state)
        core.sense("sensor", [1])
        self.assertEqual(state, before)

    def test_outcome_once(self):
        for b,h in [(1,0), (0,1)]:
            core = fresh()
            for s in ("дом", "звук", "лай", "дом"):
                core.hear(s)
            token = core.action_token("A")
            core.outcome("A", token, b, h)
            state = replace(core.chemistry)
            self.assertEqual(state.dopamine > 0, b == 1)
            with self.assertRaises(ValueError):
                core.outcome("A", token, b, h)
            self.assertEqual(state, core.chemistry)

    def test_passive(self):
        c = fresh()
        for _ in range(2):
            c.process(dict(channel="passive", speaker_id="A", benefit=1., harm=0., features={}))
            if _ == 0:
                first = c.chemistry.rpe
        self.assertLess(c.chemistry.rpe, first)
        self.assertGreater(c.chemistry.noradrenaline, 0.)

    def test_progress_and_coupling(self):
        s = Homeostasis()
        for _ in range(8):
            s.observe(.8, .9)
        self.assertAlmostEqual(s.progress, 0.)
        for _ in range(6):
            s.observe(.1, .9)
        self.assertGreater(s.progress, 0.)
        self.assertGreater(s.coupling, .5)
        self.assertEqual(s.dopamine, 0.)

    def test_control_matches_v46(self):
        base, control = make_core(Core46), fresh(False)
        for x in ["дом", "звук", "лай", "лес", "звук", "шум"]*3:
            self.assertEqual(base.hear(x), control.hear(x))
            self.assertEqual(base.energy, control.energy)
        base.tick_idle()
        control.tick_idle()
        self.assertEqual(base.associative.semantic.dump(), control.associative.semantic.dump())

    def test_error_modulates_learning(self):
        off, on = reversal(False), reversal(True)
        self.assertGreater(on[10]["eta"], off[10]["eta"])
        self.assertLess(on[11]["surprise"], off[11]["surprise"])

    def test_sleep_and_no_phantom_observations(self):
        c = fresh()
        for x in ["дом","звук"]*8:
            c.hear(x)
        learned = [r for r in c.associative.semantic.rows if r.role == NEXT and r.heat>2]
        self.assertTrue(learned)
        strength = learned[0].strength
        before = replace(c.chemistry)
        size = len(c.associative.semantic.rows)
        for _ in range(16):
            c.tick_idle()
        self.assertGreater(c.chemistry.sleep_depth, 0.)
        self.assertLess(c.chemistry.adenosine, before.adenosine)
        self.assertLess(c.chemistry.cortisol, before.cortisol)
        self.assertGreater(learned[0].strength, strength)
        self.assertEqual(len(c.associative.semantic.rows), size)

    def test_competition_and_learning_in_silence(self):
        rows = stream(True, True, 470)
        self.assertTrue(any(not r["answer"] and r["eta"] is not None for r in rows[8:]))
        self.assertTrue(all(0 <= r["energy"] <= 1 for r in rows))

    def test_snapshots(self):
        with TemporaryDirectory() as d:
            core = fresh()
            for x in ["дом", "звук", "дом"]:
                core.hear(x)
            for ext in ("json", "safetensors"):
                p = Path(d)/("state."+ext)
                core.save(p)
                self.assertEqual(core.chemistry, Core47.load(p, backend="py").chemistry)
            p = Path(d)/"old.json"
            make_core(Core46).save(p)
            self.assertEqual(Core47.load(p, backend="py").chemistry, Homeostasis())

    def test_malformed_state(self):
        for key, value in [("dopamine", 1.1), ("fast_error", .2), ("cortisol", float("nan")),
                           ("enabled", 1), ("version", 48)]:
            with self.assertRaises(ValueError):
                Homeostasis.load({**Homeostasis().dump(), key:value})

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT/"kaggle_v47.ipynb").read_text()))
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v47", "exec")

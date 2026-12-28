import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from build_v48_notebook import ROOT, notebook
from diagnose_v48 import fresh, status, stimulus, timeline, traffic
from diagnose_v47 import fresh as legacy
from mara.dialogue48 import Core48, Rhythm
from mara.realtime48 import LiveClock


class ClockTests(TestCase):
    def test_no_message_regeneration(self):
        c = fresh()
        c.field.energy = .3
        for i in range(20):
            before = c.energy
            c.hear(f"сигнал {i}")
            self.assertLessEqual(c.energy, before)
        self.assertEqual(c.elapsed_ns, 0)
        c.advance(2)
        self.assertGreater(c.energy, before)

    def test_partition_and_partial_tick(self):
        a, b = fresh(), fresh()
        a.advance(65.37)
        for _ in range(6537):
            b.advance(.01)
        self.assertEqual(status(a), status(b))
        self.assertEqual(a.chemistry, b.chemistry)
        for x in (-1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                b.advance(x)

    def test_unforced_cycles(self):
        normal = timeline()
        self.assertGreaterEqual(len(normal["entries"]), 3)
        self.assertFalse(timeline(persistence=False)["entries"])
        self.assertTrue(all(0 <= r[k] <= 1 for r in normal["rows"]
                            for k in ("energy", "pressure", "depth", "arousal")))

    def test_load_shifts_phase(self):
        active = timeline(active=True)
        self.assertLess(active["entries"][0], timeline()["entries"][0])
        self.assertNotEqual(traffic(True)["end"]["energy"], traffic(False)["end"]["energy"])

    def test_sensory_surprise(self):
        expected, changed = stimulus(1.), stimulus(-1.)
        self.assertEqual(expected["before"], changed["before"])
        self.assertGreater(expected["after"]["depth"], .9)
        self.assertLess(changed["later"]["depth"], .1)
        self.assertLess(changed["next_prediction"], 0.)

    def test_quiet_perception(self):
        c = fresh()
        c.advance(66)
        self.assertGreater(c.chemistry.sleep_depth, .9)
        c.process(dict(channel="passive", speaker_id="A", features={}, benefit=0., harm=1.))
        self.assertGreater(c.chemistry.noradrenaline, .4)
        self.assertLess(c.chemistry.sleep_depth, .3)
        self.assertFalse(c.action_token("A"))

    def test_snapshot(self):
        for ext in ("json", "safetensors"):
            with TemporaryDirectory() as d:
                path = Path(d)/("state."+ext)
                c = fresh()
                c.hear("лес")
                c.advance(.375)
                c.save(path)
                clone = Core48.load(path, backend="py")
                self.assertIsInstance(clone.chemistry, Rhythm)
                self.assertEqual(c.elapsed_ns, clone.elapsed_ns)
                for core in (c, clone):
                    core.advance(65.625)
                self.assertEqual(status(c), status(clone))
                legacy().save(path)
                migrated = Core48.load(path, backend="py")
                self.assertEqual(migrated.field.regen, 0.)
                self.assertIsInstance(migrated.chemistry, Rhythm)

    def test_live_background(self):
        c = fresh()
        with LiveClock(c) as clock:
            deadline = time.monotonic()+3
            while not c.elapsed_ns and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertGreater(c.elapsed_ns, 0)
            self.assertLess(clock.call(status)["energy"], 1.)
            with self.assertRaises(RuntimeError):
                clock.start()
        clock.close()
        with self.assertRaises(RuntimeError):
            clock.call(status)

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT/"kaggle_v48.ipynb").read_text()))
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v48", "exec")

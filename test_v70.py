import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase, skipUnless

from build_v70_notebook import ROOT, notebook
from diagnose_v69 import fresh as previous
from diagnose_v70 import prepared, reference, trial
from mara.dialogue70 import Core70, CAP, MODES, STEP, QUANTUM, SWITCH
from mara.realtime48 import LiveClock
from mara.tensor_backend import LIB


class NotebookTest(TestCase):
    def test_notebook(self):
        p = ROOT/"kaggle_v70.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")


@skipUnless(LIB.is_file(),"build libmara first")
class AttentionTests(TestCase):
    def test_signal_between_quanta(self):
        c = prepared()
        a = c.signal(1,0,6,.2)
        c.advance_ns(STEP-1)
        self.assertEqual(c.jobs[a].progress,0)
        c.advance_ns(1)
        before = deepcopy(c.jobs[a].frontier)
        b = c.signal(2,0,2,.99)
        c.advance(.1)
        self.assertEqual(c.running,b)
        self.assertEqual(c.jobs[a].frontier,before)
        c.advance(.6)
        self.assertTrue(c.jobs[a].resumes)
        for v,target in zip(c.resolve(a,1.,0.),reference(1,6)):
            self.assertAlmostEqual(v,target,places=12)

    def test_serial_and_round_robin(self):
        for policy,expected in (("serial",[1,1,1,2,2,2]),("round_robin",[1,2,1,2,1,2])):
            c = prepared(attention=policy)
            c.signal(0,0,3,.1)
            c.signal(1,0,3,.9)
            trace = []
            for _ in range(6):
                c.advance(.1)
                trace.append(c.running)
            self.assertEqual(trace,expected)
            self.assertAlmostEqual(sum(j.cost for j in c.jobs.values()),
                                   6*QUANTUM+SWITCH*(1 if policy=="serial" else 5))

    def test_fatigue_and_recovery(self):
        c = prepared()
        c.signal(0,0,5,.9)
        c.signal(1,0,5,.85)
        c.advance(.1)
        fatigue = c.jobs[1].fatigue
        c.advance(.1)
        self.assertEqual(c.running,2)
        self.assertLess(c.jobs[1].fatigue,fatigue)

    def test_read_only_and_chunking(self):
        for mode in MODES:
            c,d = prepared(attention=mode),prepared(attention=mode)
            old = deepcopy(c.experience)
            for agent in (c,d):
                for i in range(3):
                    agent.signal(i,0,5,.6)
            c.advance(1.5)
            for _ in range(15):
                d.advance(.1)
            self.assertEqual(c.inspect_jobs(),d.inspect_jobs())
            self.assertEqual(c.experience,old)
            for j in c.jobs.values():
                self.assertTrue(j.done)
                for v,target in zip((j.good,j.bad),reference(j.state,5)):
                    self.assertAlmostEqual(v,target,places=12)

    def test_real_feedback_only(self):
        c = prepared()
        a = c.signal(3,0,1,.5)
        old = deepcopy(c.sources)
        with self.assertRaises(ValueError):
            c.resolve(a,1.,0.)
        c.advance(.1)
        self.assertEqual(c.sources,old)
        with self.assertRaises(ValueError):
            c.resolve(a,1.,-1.)
        c.resolve(a,1.,0.)
        self.assertGreater(c.sources[3].good,.5)
        self.assertLess(c.sources[3].bad,.5)
        self.assertEqual(c.sources[4],old[4])
        with self.assertRaises(ValueError):
            c.resolve(a,1.,0.)

    def test_frozen(self):
        c = prepared()
        c.field.frozen = True
        old = deepcopy(c.sources)
        a = c.signal(1,0,1,.5)
        c.advance(.1)
        c.resolve(a,0.,1.)
        self.assertEqual(c.sources,old)

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                c = prepared()
                for i in range(3):
                    c.signal(i,0,5,.7)
                c.advance(.47)
                path = Path(td)/("state."+ext)
                c.save(path)
                d = Core70.load(path,backend="py")
                self.assertEqual(d.memory.used,c.memory.used)
                for _ in range(12):
                    c.advance(.1)
                    d.advance(.1)
                    self.assertEqual(c.inspect_jobs(),d.inspect_jobs())

    def test_corrupt(self):
        c = prepared()
        c.signal(0,0,8,.1)
        c.advance(.2)
        data = c.dump_internal()
        data["jobs"][0]["frontier"] = [1.]*8
        with self.assertRaises(ValueError):
            Core70(backend="py").restore_internal(data)

    def test_migration(self):
        c = previous()
        c.choose(0,[0])
        c.settle(1,.1,.1)
        d = Core70(backend="py",precision="int4_sr")
        d.restore_internal(c.dump_internal())
        self.assertEqual(c.experience,d.experience)
        self.assertFalse(d.jobs)

    def test_capacity_and_cancellation(self):
        c = prepared()
        before = c.memory.used
        for i in range(CAP):
            self.assertIsNotNone(c.signal(1,0,2,.3))
        self.assertIsNone(c.signal(0,0,9,.1))
        self.assertEqual(len(c.jobs),CAP)
        c.choose(0,[0,1])
        c.settle(2,.1,.1)
        self.assertLessEqual(c.memory.peak,200)
        for key in list(c.jobs):
            c.release(key)
        self.assertEqual(c.memory.used,before+len(c.experience)-8)

    def test_background(self):
        with LiveClock(prepared()) as clock:
            clock.call(Core70.signal,0,0,2,.6)
            end = monotonic()+3
            while monotonic()<end and clock.call(Core70.inspect_jobs)[0]["progress"]<2:
                sleep(.05)
            self.assertEqual(clock.call(Core70.resolve,1,1.,0.),reference(0,2))

    def test_replay(self):
        self.assertEqual(trial(3,"bursts","plastic"),trial(3,"bursts","plastic"))

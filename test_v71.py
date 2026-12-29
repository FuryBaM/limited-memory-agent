import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v71_notebook import ROOT, notebook
from diagnose_v70 import prepared
from diagnose_v71 import WORDS, fresh, evidence, trial
from mara.dialogue49 import transitions
from mara.dialogue71 import Core71, LIMIT
from mara.tensor_backend import LIB


def trained(**opts):
    c = fresh(seed=0,mode="off",**opts)
    for word in WORDS:
        c.hear(word)
    return c


def pending():
    c = trained()
    for _ in range(800):
        c.advance(.1)
        if c.cursors:
            return c
    raise AssertionError("no pending job")


class TestNotebook(TestCase):
    def test_notebook(self):
        p = ROOT/"kaggle_v71.ipynb"
        self.assertLess(p.stat().st_size,1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(p),"exec")


@skipUnless(LIB.is_file(),"build libmara first")
class AttentionTests(TestCase):
    def test_no_memory(self):
        c = fresh()
        c.advance(80)
        self.assertEqual(c.started,0)

    def test_no_external_evidence(self):
        c = trained()
        before = evidence(c),deepcopy(c.experience),deepcopy(c.sources),c.memory.clock
        c.advance(80)
        self.assertGreater(c.completed,0)
        self.assertGreater(c.internal_cost,0.)
        self.assertEqual(before,(evidence(c),c.experience,c.sources,c.memory.clock))
        self.assertEqual(c.started,c.completed+c.faded+len(c.cursors))

    def test_ablations(self):
        off = trained(initiation=0.)
        off.advance(80)
        self.assertEqual(off.started,0)
        a,_,events = trial(0,"open_loop")
        self.assertGreater(a["steps"],0)
        self.assertFalse(any(e["injected"] for e in events))
        self.assertGreater(trial(0,"closed")[0]["injected"],0.)

    def test_reordered(self):
        a = trial(0,"closed")[2]
        b = trial(0,"reverse")[2]
        self.assertTrue(a and b)
        edges = lambda seq:{(x["cue"],x["value"]) for x in seq}
        self.assertFalse(edges(a)&edges(b))

    def test_resume(self):
        c = pending()
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                p = Path(td)/("state."+ext)
                c.save(p)
                a = Core71.load(p,backend="py")
                b = Core71.load(p,backend="py")
                self.assertEqual(c.memory.used,a.memory.used)
                self.assertEqual(c.cursors,a.cursors)
                self.assertEqual(c.inspect_jobs(),a.inspect_jobs())
                a.advance(4.)
                for _ in range(40):
                    b.advance(.1)
                self.assertEqual(a.dump_internal(),b.dump_internal())

    def test_chunking(self):
        a,b = trained(),trained()
        a.advance(68.)
        for _ in range(680):
            b.advance(.1)
        self.assertEqual(a.dump_internal(),b.dump_internal())

    def test_migration(self):
        old = prepared()
        old.signal(0,0,5,.3)
        old.advance(.2)
        new = fresh()
        new.restore_internal(old.dump_internal())
        self.assertFalse(new.cursors)
        self.assertEqual(new.inspect_jobs(),old.inspect_jobs())

    def test_snapshot_rejects_dangling_cursor(self):
        data = pending().dump_internal()
        data["cursors"][0][0] = 100000
        with self.assertRaises(ValueError):
            fresh().restore_internal(data)

    def test_quarantine(self):
        c = pending()
        c.memory.speakers["A"].locked = True
        c.advance(.1)
        self.assertFalse(c.cursors)
        self.assertFalse(c.jobs)
        self.assertIsNone(c.event)

    def test_external_jobs(self):
        c = pending()
        key = c.signal(0,0,3,.9)
        c.advance(3.)
        self.assertTrue(c.jobs[key].done)
        self.assertEqual(c.resolve(key,.5,.5),(0.,0.))
        self.assertLessEqual(len(c.cursors),LIMIT)
        self.assertLessEqual(c.memory.peak,200)

    def test_isolation(self):
        c = trained()
        for w in WORDS[::-1]:
            c.hear(w,"B")
        allowed = set((r.speaker,r.cue,r.value) for r in transitions(c.associative))
        seen = set()
        for _ in range(800):
            c.advance(.1)
            if c.event:
                e = c.event
                seen.add(e["speaker"])
                self.assertIn((e["speaker"],e["cue"],e["value"]),allowed)
        self.assertEqual(seen,{"A","B"})

    def test_cancel(self):
        c = pending()
        old = c.faded
        c.release(next(iter(c.cursors)))
        self.assertEqual(c.faded,old+1)
        self.assertFalse(c.cursors)

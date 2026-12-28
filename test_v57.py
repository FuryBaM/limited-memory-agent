import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v57_notebook import ROOT, notebook
from diagnose_v56 import fresh as reference, state
from diagnose_v57 import fresh, worker, text_probe
from mara.chunks57 import Chunks, experiment
from mara.dialogue55 import available
from mara.dialogue57 import Core57, LAYOUTS
from mara.tensor_backend import LIB


@skipUnless(LIB.is_file(), "build libmara first")
class LayoutTests(TestCase):
    def test_tail_and_dispatch(self):
        for n in (1,16,33):
            for fmt in ("mixed","int4_sr"):
                expected = worker(n,fmt,"v56",1,"scalar")["samples"][0]["digest"]
                for mode in available():
                    for layout in LAYOUTS:
                        actual = worker(n,fmt,layout,1,mode)["samples"][0]
                        self.assertEqual(expected,actual["digest"],(mode,layout,n,fmt))

    def test_odd_even_swaps_and_learning(self):
        for fmt in ("int4_sr","mixed"):
            ref = reference(57,fmt,"v55")
            agents = [fresh(57,fmt,layout=m) for m in LAYOUTS]
            for word,dt in zip("дом звук лай дом звук шум".split(),(.1,.9,.5,.2,.3,1.1)):
                expected = ref.hear(word)
                ref.advance(dt)
                for c in agents:
                    self.assertEqual(c.hear(word),expected)
                    c.advance(dt)
                    self.assertEqual(state(c),state(ref))

    def test_snapshot_across_layouts(self):
        with TemporaryDirectory() as tmp:
            c = fresh(57,"int4_sr",layout="double")
            c.hear("дом")
            c.hear("звук")
            c.advance(.3)
            path = Path(tmp)/"state.json"
            c.save(path)
            other = Core57.load(path,backend="py")
            for agent in (c,other):
                agent.advance(.7)
            self.assertEqual(state(c),state(other))

    def test_bad_layout(self):
        with self.assertRaises(ValueError):
            fresh(layout="unknown")


@skipUnless(LIB.is_file(), "build libmara first")
class ChunkTests(TestCase):
    def test_local_write_and_readonly(self):
        a,b = Chunks(),Chunks()
        before = [w.data for w in a.weights]
        x = [1.]+[0.]*31
        for _ in range(5):
            a.respond(x)
        i,_ = a.respond(x,True)
        b.respond(x,True)
        after = [w.data for w in a.weights]
        self.assertEqual([j for j in range(8) if before[j]!=after[j]],[i])
        self.assertEqual(after,[w.data for w in b.weights])
        self.assertEqual(a.rng.getstate(), b.rng.getstate())
        self.assertEqual(a.load,b.load)
        self.assertEqual(set(map(len,after)),{20})

    def test_generalization_without_collapse(self):
        data = experiment(range(3))
        self.assertGreater(data["after"]["same"],data["before"]["same"])
        self.assertLess(data["after"]["different"],data["before"]["different"])

    def test_text_replay(self):
        first = text_probe(range(2))
        self.assertEqual(first, text_probe(range(2)))
        for phase in ("before", "after"):
            self.assertEqual(len(first[phase]), 4)
            self.assertTrue(all(0 <= x <= 1 for x in first[phase]))

    def test_validation(self):
        for x in ([0.]*32,[1.]*31,[float("nan")]*32):
            with self.assertRaises(ValueError):
                Chunks().respond(x,True)


class NotebookTests(TestCase):
    def test_document(self):
        path = ROOT/"kaggle_v57.ipynb"
        self.assertLess(path.stat().st_size,1000000)
        self.assertEqual(json.loads(path.read_text()),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),"v57","exec")

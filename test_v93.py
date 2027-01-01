from copy import deepcopy
import json
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v93_notebook import ROOT, notebook
from diagnose_v93 import evaluate
from mara.replay92 import Replay
from mara.replay93 import AdaptiveReplay, MODES
from mara.tensor_backend import LIB


class Notebook93(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v93.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            AdaptiveReplay("A",1,mode="bad")
        with self.assertRaises(ValueError):
            evaluate([])


@skipUnless(LIB.is_file(),"build libmara first")
class Feedback93(TestCase):
    def test_repeats_per_row(self):
        c = AdaptiveReplay("A",1)
        c.observe(0,4)
        c.observe(1,4)
        self.assertEqual(sum(c.confirmed[0]),0.)
        c.observe(0,4)
        self.assertGreater(c.confirmed[0][4],0.)
        self.assertEqual(sum(c.confirmed[1]),0.)

    def test_alternation(self):
        c = AdaptiveReplay("A",1)
        for i in range(10):
            c.observe(0,i%2)
        self.assertEqual(sum(c.confirmed[0]),0.)
        self.assertEqual(c.archive(0),c.read(0))

    def test_inhibition_and_return(self):
        for m in MODES[1:]:
            c = AdaptiveReplay("A",1,mode=m)
            with patch.object(c,"archive",return_value=[1.,0.]+[0.]*6):
                c.observe(0,1)
                self.assertEqual(c.read(0)[0],1.)
                c.observe(0,1)
                first = c.read(0)[0]
                self.assertLess(first,1.)
                for _ in range(6):
                    c.observe(0,1)
                self.assertLess(c.read(0)[0],first)
                if m=="inhibit":
                    self.assertEqual(c.read(0)[1],0.)
                else:
                    self.assertAlmostEqual(sum(c.read(0)),1.)
                    self.assertGreater(c.read(0)[1],.9)
                for _ in range(8):
                    c.observe(0,0)
                self.assertGreater(c.read(0)[0],.99)

    def test_no_self_confirmation(self):
        c = AdaptiveReplay("A",1)
        for _ in range(8):
            c.observe(0,2)
        state = deepcopy((c.confirmed,c.last_seen))
        c.advance(600)
        self.assertEqual((c.confirmed,c.last_seen),state)
        self.assertTrue(all(abs(sum(row)-1)<1e-10 for row in c.memory))

    def test_no_fabricated_support(self):
        c = AdaptiveReplay("A",1)
        c.confirmed[0][3] = 1.
        self.assertEqual(sum(c.read(0)),0.)

    def test_baseline(self):
        a,b = Replay("A",17),AdaptiveReplay("A",17,mode="v92")
        for c in (a,b):
            for i in range(24):
                c.observe(i%3,i//8)
                c.advance(6)
            c.advance(600)
        self.assertEqual(a.memory,b.memory)
        self.assertEqual(a.energy,b.energy)

    def test_paired_inputs(self):
        summary = evaluate([1],steps=5)["summary"]
        for k in ("stable","change","noise","unpriced"):
            self.assertTrue(all(row[0]==summary[k]["v92"][0] for row in summary[k].values()))
        self.assertEqual(len(summary["continuous"]["slow"]),27)

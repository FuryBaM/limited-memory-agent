from copy import deepcopy
import json
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v92_notebook import ROOT, notebook
from diagnose_v92 import expose, train, rest, evaluate
from mara.replay92 import Replay
from mara.tensor_backend import LIB


class Notebook92(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v92.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_validation(self):
        with self.assertRaises(ValueError):
            Replay("ABCD",1,route="bad")
        with self.assertRaises(ValueError):
            evaluate([])


@skipUnless(LIB.is_file(),"build libmara first")
class Sleep92(TestCase):
    def test_pairs_and_boundaries(self):
        for x,y in ((0,0),(3,4),(4,3),(27,7)):
            c = Replay("A",42)
            for _ in range(6):
                c.observe(x,y)
            self.assertGreater(c.read(x)[y],0.)
            self.assertEqual(sum(sum(map(bool,c.read(i))) for i in range(28)),1)

    def test_single_observation_cannot_self_confirm(self):
        c = Replay("A",42)
        c.observe(2,5)
        before = deepcopy(c.memory)
        c.advance(1200)
        self.assertEqual(before,c.memory)
        self.assertEqual(c.replay_path,0.)

    def test_zero_depth(self):
        c = Replay("A",1)
        for _ in range(10):
            c.observe(0,6)
        before = deepcopy(c.memory)
        c.reactivate(0,0.)
        self.assertEqual(before,c.memory)

    def test_reactivation_without_input(self):
        c = Replay("A",1)
        for _ in range(8):
            c.observe(0,6)
        c.observe(0,1)
        old = c.memory[0][6]
        frozen = deepcopy(c)
        frozen.route = "off"
        before = deepcopy(frozen.memory)
        with patch.object(Replay,"observe",side_effect=AssertionError):
            frozen.advance(600)
            c.advance(600)
        self.assertEqual(before,frozen.memory)
        self.assertGreater(c.memory[0][6],old)
        self.assertGreater(c.replay_cost,0.)
        self.assertEqual(c.weights,frozen.weights)
        self.assertAlmostEqual(sum(c.memory[0]),1.)

    def test_replay_does_not_write_evidence(self):
        c = Replay("A",1)
        for _ in range(8):
            c.observe(0,6)
        b = c.banks[1]
        before = (b.links.state(),b.evidence.state())
        c.reactivate(0,1.)
        self.assertEqual(before,(b.links.state(),b.evidence.state()))

    def test_paired_trials(self):
        c,w = train(0,10)
        expose(c,w,0,"noise")
        old = deepcopy(c.memory)
        rows = rest(c,w,"replay")
        self.assertEqual(old,c.memory)
        self.assertEqual(rows,rest(c,w,"replay"))
        self.assertEqual(rows[0],rest(c,w,"off")[0])
        for a in rows:
            self.assertAlmostEqual(a["all"]*28,rows[0]["all"]*28+a["repaired"]-a["lost"])

    def test_chunked_time(self):
        c,w = train(0,5)
        c.route = "replay"
        d = deepcopy(c)
        c.advance(600)
        for _ in range(60):
            d.advance(10)
        self.assertEqual(c.memory,d.memory)
        self.assertEqual(c.energy,d.energy)

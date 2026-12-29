import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v74_notebook import ROOT, notebook
from diagnose_v74 import disagreement, grouping, persistence, fresh, stimuli, evaluate
from mara.dialogue73 import Core73
from mara.dialogue74 import Core74, RankSource
from mara.tensor_backend import LIB


class Measures(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v74.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_pair_stats(self):
        a,b = [0,1,0],[1,0,1]
        self.assertEqual(grouping(a),grouping(b))
        self.assertEqual(persistence([a,b],[a,b]),dict(own=1.,other=0.))
        self.assertEqual(persistence([a,b],[b,a]),dict(own=0.,other=1.))
        self.assertAlmostEqual(disagreement([a,a,b]),2/3)
        self.assertEqual(disagreement([grouping(a),grouping(b)]),0.)

    def test_streams(self):
        a,b = RankSource(),RankSource(stream=1)
        self.assertEqual(bytes(a.draw(2,1,.5)),bytes(a.draw(2,1,.5)))
        self.assertNotEqual(bytes(a.draw(2,1,.5)),bytes(b.draw(2,1,.5)))
        self.assertNotEqual(bytes(a.draw(2,1,.5)),bytes(a.draw(2,2,.5)))
        with self.assertRaises(ValueError):
            RankSource("invalid")
        with self.assertRaises(ValueError):
            RankSource("live",hardware=-1)

    def test_fresh_entropy(self):
        source = RankSource("live")
        with patch("mara.dialogue74.entropy_words",side_effect=[(bytes(8),1),(b"\xff"*8,0)]) as f:
            self.assertLess(max(source.draw(0,0,1)),0)
            self.assertGreater(min(source.draw(0,0,1)),0)
            self.assertEqual(list(RankSource("off").draw(0,0,1)),[0.]*8)
            self.assertEqual(f.call_count,2)
        self.assertEqual((source.hardware,source.fallback),(1,1))


@skipUnless(LIB.is_file(),"build libmara first")
class Integration(TestCase):
    def test_live_and_off(self):
        c = fresh()
        c.hear("старт")
        bank = c.bank("A")
        x = stimuli(3)[0][0]
        c.set_rank("live")
        with patch("mara.dialogue74.entropy_words",return_value=(b"abcdefgh",1)) as f:
            bank.respond(x,isolated=True)
            bank.respond(x)
            f.assert_not_called()
            bank.respond(x,True)
            self.assertIsNone(bank.drive)
            self.assertEqual(c.dump_internal()["rank"],dict(mode="live",stream=0,hardware=1,fallback=0))
            c.set_rank("off")
            bank.respond(x,True)
            f.assert_called_once_with(1)
            self.assertIs(c.rank,bank.rank)

    def test_restore(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                path = Path(td)/("agent."+ext)
                c = fresh(rank_mode="live",mode="off")
                c.hear("старт")
                c.save(path)
                with patch("mara.dialogue74.entropy_words",return_value=(bytes(8),0)) as f:
                    a = Core74.load(path,backend="py")
                    b = Core74.load(path,backend="py")
                    f.assert_not_called()
                    for agent in (a,b):
                        self.assertEqual(agent.rank,c.rank)
                        self.assertIs(agent.bank("A").rank,agent.rank)
                        agent.bank("A").respond(stimuli(0)[0][0],True)
                    self.assertEqual(f.call_count,2)
                c.set_rank("seeded",91)
                c.save(path)
                a = Core74.load(path,backend="py")
                for obj in (a,c):
                    obj.bank("A").respond(stimuli(0)[0][0],True)
                self.assertEqual(a.bank("A").state(),c.bank("A").state())

    def test_migration(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"old.json"
            c = Core73(backend="py")
            c.hear("старт")
            c.save(path)
            a = Core74.load(path,backend="py")
            self.assertEqual(a.bank("A").state(),c.bank("A").state())
            d = a.dump_internal()
            d["rank"]["tape"] = "forbidden"
            with self.assertRaises(ValueError):
                fresh().restore_internal(d)

    def test_controls(self):
        with patch("mara.dialogue74.entropy_words",return_value=(bytes(8),0)):
            r = evaluate(2)
        for k,g in r["groups"].items():
            self.assertEqual(g["disagreement"][0],0)
            self.assertLessEqual(g["peak"],200)
            if k!="independent":
                self.assertEqual(max(g["disagreement"]),0)
                self.assertEqual(g["unique_schedules"],1)
        self.assertEqual(r["groups"]["live"]["fallback"],2*r["per_clone"])

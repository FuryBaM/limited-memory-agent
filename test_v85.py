import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v85_notebook import ROOT, notebook
from diagnose_v85 import fresh, trial, summarize
from mara.dialogue83 import Core83
from mara.dialogue85 import Core85, ContextLanguage, Synapses, assembly, CONTEXTS
from mara.language77 import key
from mara.language80 import Pulse
from mara.metabolism import MetabolicConfig
from mara.tensor_backend import LIB


class Context85(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v85.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_projection_and_saturation(self):
        s = Synapses()
        keys = [1,0xffffffff,key("фраза")]
        for i in keys:
            for _ in range(20):
                s.reinforce(i,CONTEXTS-1)
            self.assertEqual(s.contexts(i),{511:15})
        self.assertEqual(set(s.decode(511)),set(keys))
        self.assertFalse(s.contexts(key("не слышала")))
        self.assertEqual(len(bytes.fromhex(s.dump())),262144)
        self.assertEqual(s.rows,Synapses.restore(s.dump()).rows)
        for bad in [None,s.dump()[:-1]," "*len(s.dump())]:
            with self.assertRaises(ValueError):
                Synapses.restore(bad)

    def test_all_banks_required(self):
        s = Synapses()
        s.reinforce(12345,7)
        s.rows[assembly(12345)[-1]] = (0,0,0,0)
        self.assertEqual(s.contexts(12345),{})
        self.assertFalse(list(s.decode(7)))

    def test_repeated_observations_strengthen_transfer(self):
        a = ContextLanguage()
        x,y = key("один"),key("другой")
        for focus in (x,y):
            a._observe(focus,[1,2])
        once = a._expand(x)[y]
        for focus in (x,y):
            a._observe(focus,[2,1])
        a.traces.clear()
        a.contacts.clear()
        self.assertGreater(a._expand(x)[y],once)
        a._pulse = Pulse(spread=False)
        self.assertFalse(a._expand(x))


@skipUnless(LIB.is_file(),"build libmara first")
class Integration85(TestCase):
    def test_rollback(self):
        lang = ContextLanguage()
        before = lang.synapses.dump()
        cfg = MetabolicConfig(enabled=True,delta_w_scale=.045)
        lang.integrate("Новый внешний опыт",Pulse(),("",0.),1e-10,cfg)
        self.assertEqual(lang.synapses.dump(),before)
        self.assertFalse(lang.synapses.touched)
        self.assertFalse(lang.traces)
        lang.integrate("Новый внешний опыт",Pulse(),("",0.),1.,cfg)
        self.assertNotEqual(lang.synapses.dump(),before)
        self.assertGreater(lang._squared,0.)

    def test_no_self_training_or_cross_speaker_write(self):
        c = fresh()
        c.hear("Лена любит читать.")
        c.advance(5)
        with patch("mara.dialogue81.pattern",side_effect=AssertionError):
            self.assertEqual(c.hear("Что любит Лена?").text,"читать")
        before = c.language.synapses.dump()
        c.advance(5)
        c.hear("Секретная фраза.","B")
        self.assertEqual(c.language.synapses.dump(),before)

    def test_snapshot_and_migration(self):
        with TemporaryDirectory() as td:
            for cls in (Core83,Core85):
                c = fresh(cls=cls)
                c.hear("Тиму по душе бегать.")
                c.advance(5)
                for ext in ("json","safetensors"):
                    path = Path(td)/("test."+ext)
                    c.save(path)
                    other = Core85.load(path,backend="py")
                    self.assertTrue(other.language.familiar_span(key("по душе")))
                    if cls is Core85:
                        self.assertEqual(c.language.synapses.rows,other.language.synapses.rows)
                    self.assertLessEqual(other.memory.peak,200)

    def test_eviction_and_ablation(self):
        run = trial(Core85,0)
        result = summarize([run])
        self.assertLessEqual(result["peak"],200)
        self.assertEqual(result["curve"][-1],dict(fast=0,correct=2))
        self.assertEqual(result["arms"]["no_fast"]["predicted"],2)
        self.assertEqual(result["arms"]["no_weights"]["predicted"],0)
        self.assertTrue(all(p["arms"]["no_fast"]["fast"]==0 for p in run["rows"]))

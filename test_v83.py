import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v83_notebook import ROOT, notebook
from diagnose_v83 import fresh, probes
from mara.areas82 import N
from mara.dialogue82 import Core82
from mara.dialogue83 import Assemblies, Core83, COUNT, WIDTH, KEEP
from mara.language80 import LocalLanguage
from mara.tensor_backend import LIB


class Competition83(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v83.ipynb"
        doc = notebook()
        self.assertEqual(doc,json.loads(path.read_text(encoding="utf8")))
        self.assertLess(path.stat().st_size,1_000_000)
        for c in doc["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_limit_and_independence(self):
        layer = Assemblies()
        self.assertEqual(len(layer.rows),COUNT*16)
        state = {k:dict.fromkeys(range(N),1.) for k in "wmb"}
        selected = layer.compete(state)
        for row in selected.values():
            self.assertEqual(len(row),N//WIDTH*KEEP)
            self.assertEqual(max(Counter(i//WIDTH for i in row).values()),KEEP)
        layer.load[0] = .9
        changed = layer.compete(state)
        self.assertNotIn(0,changed["w"])
        self.assertIn(KEEP,changed["w"])
        self.assertEqual(changed["m"],selected["m"])
        self.assertEqual(changed["b"],selected["b"])
        layer.rest(60,1.)
        self.assertLess(layer.load[0],.4)

    def test_lateral_support(self):
        a = Assemblies()
        state = {"w":dict.fromkeys(range(KEEP+1),1.)}
        self.assertNotIn(KEEP,a.compete(state)["w"])
        a.rows[KEEP*16] = 0xF1
        self.assertEqual(a.weight(KEEP,0),1)
        self.assertEqual(a.weight(KEEP,1),15)
        self.assertIn(KEEP,a.compete(state)["w"])

    def test_energy_turnover_and_saturation(self):
        a,lang = Assemblies(),LocalLanguage()
        text = "Первый второй третий четвёртый."
        old = a.local()
        self.assertEqual(a.plasticity(lang,text,1e-8,1.),0.)
        self.assertEqual(old,a.local())
        for _ in range(16):
            a.plasticity(lang,text,1.,.045)
        self.assertTrue(any(x & 15==15 or x>>4==15 for x in a.rows))
        for _ in range(16):
            a.plasticity(lang,"тишина",1.,.045)
        self.assertFalse(any(x & 15==15 or x>>4==15 for x in a.rows))

    def test_reject_malformed(self):
        a = Assemblies()
        old = a.local()
        for patch_data in (dict(rows="01"+old["rows"][2:]),dict(rows=""),
                           dict(phase=-1),dict(load=[float("nan")]*COUNT)):
            with self.assertRaises(ValueError):
                a.restore_local({**old,**patch_data})


@skipUnless(LIB.is_file(), "build libmara first")
class Loop83(TestCase):
    def test_echo_rest_and_probes(self):
        c = fresh()
        c.hear("Лена любит читать.")
        c.advance(5)
        old = c.areas.dump(),c.areas.local()
        probes(c,[("Что любит Лена?",""),("Что умеет Лена?","")])
        self.assertEqual(old,(c.areas.dump(),c.areas.local()))
        t = c.hear("Что любит Лена?")
        self.assertEqual((t.text,t.source),("читать","broca83"))
        rows = bytes(c.areas.rows)
        with patch.object(c.motor,"render",side_effect=AssertionError):
            c.advance(10)
            c.hear("Секрет.","B")
        self.assertEqual(rows,c.areas.rows)
        self.assertLessEqual(c.memory.peak,200)

    def test_snapshots(self):
        with TemporaryDirectory() as td:
            for cls in (Core82,Core83):
                c = fresh(cls=cls)
                c.hear("Дома цветёт фиалка.")
                c.advance(5)
                for ext in ("json","safetensors"):
                    path = Path(td)/("state."+ext)
                    c.save(path)
                    other = Core83.load(path,backend="py")
                    self.assertEqual(other.areas.dump()["links"],c.areas.dump()["links"])
                    if cls is Core83:
                        self.assertEqual(other.areas.local(),c.areas.local())
                        self.assertEqual(other.areas.state,c.areas.state)
                    else:
                        self.assertFalse(any(other.areas.rows))
                    self.assertLessEqual(other.memory.peak,200)

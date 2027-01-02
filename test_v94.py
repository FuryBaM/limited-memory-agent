import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v94_notebook import ROOT, notebook
from diagnose_v94 import Core94, correction, dialogue, examples, fresh
from mara.speech94 import ROWS, Speech
from mara.tensor_backend import LIB


class Notebook94(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v94.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(path),"exec")


@skipUnless(LIB.is_file(),"build libmara first")
class Speech94(TestCase):
    def trained(self):
        c = fresh()
        self.assertFalse(c.hear("Как тебя зовут?").text)
        c.advance(3)
        c.hear("Меня зовут Мара.")
        c.advance(3)
        return c

    def test_numeric_motor(self):
        c = self.trained()
        with patch.object(c.motor,"render",wraps=c.motor.render) as render:
            t = c.hear("Как тебя зовут?")
            self.assertEqual(t.text,"Меня зовут Мара.")
            self.assertEqual(t.source,"broca94")
            plan = render.call_args.args[0]
            self.assertEqual(len(plan),3)
            self.assertTrue(all(len(s)==8 and all(type(x)==int for x in s) for s in plan))
        self.assertLessEqual(c.memory.peak,200)

    def test_isolation(self):
        c = self.trained()
        c.memory.speakers["A"].locked = True
        before = c.speech.dump()
        with patch.object(c.motor,"render") as render:
            self.assertFalse(c.hear("Как тебя зовут?").text)
            self.assertFalse(c.listen())
            render.assert_not_called()
        self.assertEqual(c.speech.dump()["rows"],before["rows"])
        self.assertFalse(c.hear("Как тебя зовут?","B").text)

    def test_context(self):
        for name,lines,prompt,expected in list(examples(0))[-2:]:
            self.assertTrue(dialogue(0,Core94,lines,prompt,expected)["exact"])
            if name=="mix":
                self.assertFalse(dialogue(0,Core94,lines,prompt,expected,False)["exact"])

    def test_idle_no_self_confirmation(self):
        c = fresh()
        c.hear("Рита любит плавать.")
        def observations():
            return [(k,a,t,j) for k,x,a,b,t,j in c.speech.dump()["rows"]]
        before = observations()
        with patch.object(c.motor,"render") as render:
            c.advance(60)
            render.assert_not_called()
        for _ in range(12):
            c.listen()
        self.assertEqual(before,observations())

    def test_correction(self):
        run = correction(3)
        self.assertEqual(run["off"]["weights"],run["before"]["weights"])
        self.assertNotEqual(run["off"]["weights"],run["on"]["weights"])
        self.assertGreater(run["on"]["replay_cost"],0.)

    def test_budget(self):
        s = Speech(42)
        s.learn(["one"],1.,1.,1.,.045)
        self.assertFalse(s.rows)
        for i in range(50):
            s.learn([f"x{i}",f"y{i}"],1.,0.,1.,.045)
            self.assertLessEqual(len(s.rows),ROWS)
        self.assertEqual(len(s.rows),ROWS)
        data = s.dump()
        self.assertEqual(Speech.restore(data,42).dump(),data)
        data["context"][0][0] = 1<<512
        with self.assertRaises(ValueError):
            Speech.restore(data,42)

    def test_snapshot(self):
        c = self.trained()
        c.hear("Как тебя зовут?")
        self.assertTrue(c.action_token("A"))
        with TemporaryDirectory() as td:
            for suffix in ("json","safetensors"):
                path = Path(td)/("speech."+suffix)
                c.save(path)
                restored = Core94.load(path,backend="py")
                self.assertEqual(c.speech.dump(),restored.speech.dump())
                self.assertFalse(restored.action_token("A"))

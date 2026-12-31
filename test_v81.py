import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v81_notebook import ROOT, notebook
from diagnose_v78 import chain
from diagnose_v81 import fresh
from mara.broca81 import Broca, pattern
from mara.dialogue80 import Core80
from mara.dialogue81 import Core81, MotorCompetition, UNIT, sensory_pairs
from mara.tensor_backend import LIB


class Contracts81(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v81.ipynb"
        doc = notebook()
        self.assertEqual(doc,json.loads(path.read_text(encoding="utf8")))
        self.assertLess(path.stat().st_size,1_000_000)
        checkout = "".join(doc["cells"][1]["source"]).split('["checkout"')[1].split("cwd=folder")[0]
        for n in (77,78,81):
            self.assertIn(f"diagnose_v{n}.py", checkout)
        for cell in doc["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),str(path),"exec")

    def test_contract(self):
        b = Broca()
        data = b.dump()
        for changes in (dict(weights="01"),dict(echo=[1]),dict(alphabet="aa"),
                        dict(strength=2),dict(gain=[float("nan")]*32)):
            with self.assertRaises(ValueError):
                Broca.restore({**data,**changes})
        self.assertEqual(MotorCompetition("").motor_cost("кот",1.),3*UNIT)

    def test_echo_is_not_training(self):
        b = Broca()
        x = pattern("тест")
        old = b.dump()
        b.hear_self(x,x)
        self.assertEqual(b.response(x),.5)
        b.fade(5)
        self.assertGreater(b.response(x),.5)
        self.assertEqual(old["weights"],b.dump()["weights"])
        self.assertEqual(old["gain"],b.gain)


@skipUnless(LIB.is_file(), "build libmara first")
class Speech81(TestCase):
    def test_decoder_depends_on_weights(self):
        x = pattern("сигнал")
        for target in ("foo","новый дом"):
            b = Broca()
            self.assertEqual(b.render(x,32),"")
            b.learn([(x,target)],1.,.045)
            self.assertEqual(b.render(x,32),target)
            with self.assertRaises(ValueError):
                b.render(target,32)
            b.weights = type(b.weights)()
            self.assertEqual(b.render(x,32),"")

    def test_word_budget(self):
        b = Broca()
        text = "Здесь тихо и тепло."
        b.learn(sensory_pairs(text),1.,.045)
        self.assertEqual(b.render(pattern(text),32),text)
        self.assertEqual(b.render(pattern(text),10),"Здесь тихо")
        self.assertEqual(b.render(pattern(text),4),"")
        old = b.dump()
        self.assertEqual(b.learn(sensory_pairs("Новые слова"),.00001,.045),0)
        self.assertEqual(b.dump(),old)

    def trained(self):
        c = fresh(0)
        lines, questions = chain(0)
        for line in lines:
            c.hear(line)
            c.advance(5)
        return c, questions[0]

    def test_production_and_credit(self):
        c,(question,answer) = self.trained()
        with patch.object(c.motor,"render",wraps=c.motor.render) as render:
            turn = c.hear(question)
            render.assert_called_once()
            signal,credits = render.call_args.args
            self.assertIsInstance(credits,int)
            self.assertTrue(all(type(i)==int for i in signal))
        self.assertEqual((turn.text,turn.source),(answer,"broca81"))
        self.assertEqual(c.motor_event["source"],"self")
        self.assertEqual(c.motor.echo,pattern(answer))
        self.assertAlmostEqual(turn.action_cost,len(answer)*c.motor_event["unit"])
        b = c.metabolism.last
        self.assertAlmostEqual(b.total_cost,b.action_cost+b.plastic_burn+b.maint_burn+b.search_cost)
        token = c.action_token("A")
        before = c.motor.gain.copy()
        c.outcome("A",token,1.,0.)
        self.assertGreater(sum(c.motor.gain),sum(before))
        self.assertFalse(c.motor.recent)
        with self.assertRaises(ValueError):
            c.outcome("A",token,1.,0.)
        self.assertLessEqual(c.memory.peak,200)

    def test_negative_feedback(self):
        c,(question,_) = self.trained()
        c.hear(question)
        before = sum(c.motor.gain)
        c.outcome("A",c.action_token("A"),0.,1.)
        self.assertLess(sum(c.motor.gain),before)

    def test_no_copy_fallback(self):
        c,(question,answer) = self.trained()
        self.assertEqual(c.language.recall(question)[0],answer)
        c.motor = Broca()
        t = c.hear(question)
        self.assertEqual(t.text,"")
        self.assertFalse(t.allowed)
        self.assertEqual(t.action_cost,0.)
        self.assertIsNone(c.action_token("A"))

    def test_locked_silent_private(self):
        c = fresh()
        with patch.object(c.motor,"render",side_effect=AssertionError):
            c.hear("Знакомство.")
            old = c.motor.dump()
            c.hear("Секрет.","B")
            c.memory.speakers["A"].locked = True
            self.assertFalse(c.hear("Привет.").allowed)
            self.assertEqual(c.motor.dump(),old)
        f = Core81(backend="py",frozen=True)
        f.hear("Дерево.")
        self.assertFalse(f.motor.alphabet)

    def test_snapshot(self):
        c,(q,_) = self.trained()
        c.hear(q)
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                path = Path(td)/("state."+ext)
                c.save(path)
                other = Core81.load(path,backend="py")
                self.assertEqual(other.motor.dump(),c.motor.dump())
                self.assertFalse(other.motor.recent)
                self.assertLessEqual(other.memory.peak,200)
                old = Core80(backend="py")
                old.hear("Дождь.")
                old.save(path)
                migrated = Core81.load(path,backend="py")
                self.assertEqual(old.language.extra(),migrated.language.extra())
                self.assertFalse(migrated.motor.alphabet)

    def test_shared_suffix_with_unequal_frequency(self):
        b = Broca()
        for s in ("рисовать", "танцевать", "танцевать"):
            b.learn(sensory_pairs(s), 1., .045)
        for s in ("рисовать", "танцевать"):
            self.assertEqual(b.render(pattern(s),32),s)

    def test_emission_can_be_trained_to_differ_from_candidate(self):
        c, (question, answer) = self.trained()
        c.motor = Broca()
        c.motor.learn([(pattern(answer),"новый звук")], 1., .045)
        t = c.hear(question)
        self.assertEqual(c.activity80["prediction"], answer)
        self.assertEqual(t.text, "новый звук")
        self.assertEqual(c.motor.echo,pattern(t.text))
        self.assertEqual(c.motor.recent, pattern(answer))
        self.assertAlmostEqual(t.action_cost, len(t.text)*c.motor_event["unit"])

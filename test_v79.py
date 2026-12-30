import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v79_notebook import ROOT, notebook
from diagnose_v79 import fresh, probes
from mara.allocation79 import Allocation, SEARCH, forecast
from mara.dialogue78 import Core78
from mara.dialogue79 import Core79
from mara.tensor_backend import LIB


class Controller79(TestCase):
    def test_delayed_outcome_both_signs(self):
        for word, sign in (("летать", 1), ("плавать", -1)):
            policy = Allocation()
            policy.pending = ("write", .2, (0, 0.), forecast("летать", .9), (0, 0.))
            credit = policy.settle(["любит", word])
            self.assertGreater(sign*credit["gain"], 0)
            self.assertIsNone(policy.settle(["летать"]))
            self.assertAlmostEqual(sum(v.mass for v in policy.values["write"]), 1)
            self.assertEqual(sum(v.mass for v in policy.values["search"]), 0.)

    def test_paired_controls(self):
        p = Allocation()
        p.price = .025
        before = p.dump()
        grid = probes(p, .4)
        self.assertEqual(before, p.dump())
        self.assertEqual(grid["normal"][-1], "search")
        self.assertEqual(grid["swapped"][-1], "write")
        for arm in grid.values():
            self.assertEqual(arm[0], "save")
        self.assertEqual(p.bids(1., SEARCH/2), {"save": 0.})

    def test_invalid(self):
        for bad in (dict(price=float("nan")), dict(values={}), dict(pending=["write",0]),
                    dict(pending=["search",1,[0,2],[0,0],[0,0]])):
            with self.assertRaises(ValueError):
                Allocation.restore({**Allocation().dump(), **bad})

    def test_notebook(self):
        p = ROOT/"kaggle_v79.ipynb"
        self.assertLess(p.stat().st_size, 1_000_000)
        doc = notebook()
        self.assertEqual(doc, json.loads(p.read_text(encoding="utf8")))
        checkout = "".join(doc["cells"][1]["source"]).split('["checkout"')[1].split('cwd=folder')[0]
        for n in (77,78,79):
            self.assertIn(f"diagnose_v{n}.py",checkout)
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(p), "exec")


@skipUnless(LIB.is_file(), "build libmara first")
class Live79(TestCase):
    def test_no_budget(self):
        c = fresh()
        c.field.energy = 0.
        c.hear("У меня собака.")
        self.assertEqual(c.last_operation["op"], "save")
        self.assertEqual(c.language.nonzero(), 0)
        self.assertFalse(c.language.traces)
        self.assertFalse(c.language.alphabet)
        self.assertIsNone(c.allocation.pending)

    def test_rollback(self):
        c = fresh()
        before = c.language.extra(), c.language.dump()
        d = dict(op="write", known=0., cost=0.)
        change = c.allocation.write(c.language, "У меня собака.", d, .00001, c.metabolism.config)
        self.assertEqual(change,(0.,0.))
        self.assertEqual(d["op"], "save")
        self.assertEqual(before,(c.language.extra(), c.language.dump()))
        self.assertIsNone(c.allocation.pending)

    def test_one_charge_and_credit(self):
        c = fresh()
        text = "Барсик любит плавать."
        c.hear(text)
        self.assertEqual(c.last_operation["op"], "write")
        self.assertIsNone(c.last_operation["credit"])
        self.assertAlmostEqual(c.last_operation["cost"], c.metabolism.last.plastic_burn)
        before = c.language.extra(), c.language.dump()
        c.hear(text)
        self.assertEqual(c.last_operation["op"], "search")
        self.assertGreater(c.last_operation["credit"]["gain"], 0)
        b = c.metabolism.last
        self.assertEqual(b.search_cost, SEARCH)
        self.assertAlmostEqual(b.total_cost, SEARCH+b.maint_burn+b.action_cost+b.plastic_burn)
        self.assertEqual(b.dw_language, 0.)
        self.assertEqual(before,(c.language.extra(), c.language.dump()))

    def test_private_credit(self):
        c = fresh()
        c.hear("У меня собака.")
        state = c.allocation.dump()
        c.hear("Собака.", "B")
        self.assertIsNone(c.last_operation)
        c.advance(.2)
        self.assertEqual(state, c.allocation.dump())
        c.memory.speakers["A"].locked = True
        c.hear("Собака.")
        self.assertIsNone(c.last_operation)
        c.new_session("A")
        self.assertIsNone(c.allocation.pending)
        f = Core79(backend="py", frozen=True)
        f.hear("У меня собака.")
        self.assertEqual(f.allocation.dump(), Allocation().dump())

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for ext in ("json","safetensors"):
                path = Path(td)/("state."+ext)
                old = Core78(backend="py", metabolic_energy=True)
                old.hear("Мир вокруг.")
                old.save(path)
                c = Core79.load(path, backend="py")
                self.assertEqual(c.language.extra(), old.language.extra())
                c.hear("Барсик любит плавать.")
                c.save(path)
                d = Core79.load(path, backend="py")
                self.assertEqual(d.allocation.dump(), c.allocation.dump())
                for agent in (c,d):
                    agent.hear("Плавать.")
                    self.assertLessEqual(agent.memory.peak, 200)
                self.assertEqual(d.last_operation, c.last_operation)
                self.assertEqual(d.energy, c.energy)

    def test_search_can_earn_credit_only_on_external_confirmation(self):
        from diagnose_v78 import chain
        lines, questions = chain(0)
        q, a = questions[0]
        for observed, sign in ((a, 1), ("совсем другое", -1)):
            c = fresh()
            for line in lines:
                c.language.learn(line)
            c.allocation.price = .02
            self.assertEqual(c.hear(q).text, a)
            self.assertIsNone(c.last_operation["credit"])
            c.hear(observed)
            credit = c.last_operation["credit"]
            self.assertEqual(credit["op"], "search")
            self.assertGreater(sign*credit["gain"], 0)

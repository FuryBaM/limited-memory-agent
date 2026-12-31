import json
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from build_v80_notebook import ROOT, notebook
from diagnose_v78 import chain
from diagnose_v80 import fresh, trial
from mara.dialogue78 import Core78
from mara.dialogue79 import Core79
from mara.dialogue80 import Core80
from mara.language77 import key
from mara.language80 import LocalLanguage, Contact
from mara.tensor_backend import LIB


class Infrastructure80(TestCase):
    def test_no_hop_limit_or_cycle_amplification(self):
        layer = LocalLanguage()
        layer.traces = {i: (3 << i, 1) for i in range(1, 9)}
        layer.contacts = {k: Contact() for k in layer.traces}
        wave = layer._expand(1)
        self.assertEqual(set(wave), set(range(2, 9)))
        self.assertTrue(0 < wave[8] < wave[5] < wave[2] < 1.)
        layer.contacts[3].gain = .5
        self.assertLess(layer._expand(1)[8], wave[8])

    def test_decay_and_eviction(self):
        l = LocalLanguage()
        l._observe(1, [101])
        l.contacts[1] = Contact(1.5, 1.)
        l.fade(20)
        self.assertAlmostEqual(l.contacts[1].eligibility, exp(-1))
        self.assertEqual(l.contacts[1].gain, 1.5)
        for i in range(2, 40):
            l._observe(i, [101])
        self.assertEqual(l.traces.keys(), l.contacts.keys())
        self.assertEqual(len(l.contacts), 24)
        self.assertNotIn(1, l.contacts)
        self.assertEqual(l.contacts[39], Contact())

    def test_bad_local_state(self):
        l = LocalLanguage()
        l._observe(1,[3])
        for changes in (dict(rows=[]), dict(rows=[[2,1.,.3]]), dict(average=float("nan")),
                        dict(rows=[[1,.2,-1]]), dict(forecast=[3,1.2])):
            with self.assertRaises(ValueError):
                l.restore_local({**l.local_state(), **changes})

    def test_notebook(self):
        p = ROOT/"kaggle_v80.ipynb"
        doc = notebook()
        self.assertLess(p.stat().st_size, 1_000_000)
        self.assertEqual(json.loads(p.read_text(encoding="utf8")), doc)
        checkout = "".join(doc["cells"][1]["source"]).split('["checkout"')[1].split('cwd=folder')[0]
        for n in (77,78,80):
            self.assertIn(f"diagnose_v{n}.py", checkout)
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(p), "exec")


@skipUnless(LIB.is_file(), "build libmara first")
class Live80(TestCase):
    def test_concurrent(self):
        with patch("mara.allocation79.Allocation.begin", side_effect=AssertionError):
            c = fresh()
            self.assertFalse(hasattr(c, "allocation"))
            lines, questions = chain(0)
            for line in lines:
                c.hear(line)
                c.advance(5)
            q, a = questions[0]
            before = c.language.local_state()
            self.assertEqual(c.language.recall(q)[0], a)
            self.assertEqual(c.language.local_state(), before)
            c.hear(q)
            r = c.activity80
            self.assertEqual(r["prediction"], a)
            self.assertGreaterEqual(r["depth"], 2)
            self.assertGreater(r["packed"], 0)
            self.assertGreater(c.metabolism.last.search_cost, 0)
            self.assertGreater(c.metabolism.last.plastic_burn, 0)
            self.assertLessEqual(c.memory.peak, 200)

    def test_delayed_global_signal_only_affects_eligible_rows(self):
        for text, sign in (("зет",1), ("мир",-1)):
            c = fresh()
            l = c.language
            l._observe(1, [22])
            l._observe(2, [22])
            l.contacts[1].eligibility = .75
            l.forecast = (key("зет"), .8)
            c.advance(3)
            c.hear(text)
            self.assertGreater(sign*(l.contacts[1].gain-1), 0)
            self.assertEqual(l.contacts[2].gain, 1.)
            self.assertEqual(c.activity80["prediction"], "")

    def test_disabled_feedback(self):
        c = fresh()
        c.feedback80 = False
        c.hear("Один два три.")
        c.language.forecast = (key("слово"), .8)
        c.hear("слово")
        self.assertGreater(c.activity80["modulation"],0)
        self.assertEqual(c.activity80["drift"],0)

    def test_no_language_writes_on_exhaustion(self):
        for energy in (0., .000001):
            c = fresh()
            c.field.energy = energy
            c.hear("Один два три.")
            self.assertFalse(c.language.alphabet)
            self.assertFalse(c.language.contacts)
            self.assertFalse(c.language.traces)
            self.assertEqual(c.language.nonzero(), 0)

    def test_isolation_and_session(self):
        c = fresh()
        c.hear("Утром идёт дождь.")
        old = c.language.local_state()
        with patch.object(c.language, "propagate", side_effect=AssertionError):
            c.hear("Дождь.", "B")
            self.assertIsNone(c.activity80)
            c.memory.speakers["A"].locked = True
            c.hear("Дождь.")
        self.assertEqual(old, c.language.local_state())
        c.new_session("A")
        self.assertFalse(any(v.eligibility for v in c.language.contacts.values()))
        f = Core80(backend="py", frozen=True)
        f.hear("Дождь.")
        self.assertFalse(f.language.contacts)

    def test_no_answers_in_stream(self):
        lines, questions = chain(1)
        cls = Core80.hear
        with patch.object(Core80, "hear", autospec=True, side_effect=cls) as calls:
            trial(1, "local")
        self.assertEqual([call.args[1] for call in calls.call_args_list],
                         lines+[q for q,_ in questions for _ in range(2)])

    def test_snapshot(self):
        with TemporaryDirectory() as td:
            for ext in ("json", "safetensors"):
                for base in (Core78, Core79, Core80):
                    p = Path(td)/("state."+ext)
                    c = base(backend="py", metabolic_energy=True)
                    c.hear("Один два три.")
                    # A disk restart drops unresolved social actions by contract.
                    c.memory.speakers["A"].pending_turn = None
                    c.save(p)
                    d = Core80.load(p, backend="py")
                    self.assertEqual(c.language.extra(), d.language.extra())
                    self.assertFalse(hasattr(d, "allocation"))
                    self.assertEqual(d.language.contacts.keys(), d.language.traces.keys())
                    if base is Core80:
                        self.assertEqual(c.language.local_state(), d.language.local_state())
                        for agent in (c,d):
                            agent.advance(1)
                            agent.hear("Один два.")
                        self.assertEqual(c.activity80, d.activity80)
                        self.assertEqual(c.energy, d.energy)

    def test_live_fork_matches_uninterrupted_first_question(self):
        from diagnose_v80 import observe
        c = fresh(0)
        lines, questions = chain(0)
        for text in lines:
            c.hear(text)
            c.advance(5)
        first = observe(c, questions[0][0])
        self.assertEqual(first, trial(0, "local")["probes"][0]["first"])

    def test_restore_cue_but_not_unfinished_action(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"mara.json"
            c = fresh()
            c.hear("Слово.")
            c.save(path)
            d = Core80.load(path, backend="py")
            self.assertTrue(d._last_cue)
            self.assertEqual(c._last_cue, d._last_cue)
            self.assertIsNone(d.memory.speakers["A"].pending_turn)
            state = json.loads(path.read_text())
            state["internal49"]["cues"]["A"] = [0.]
            path.write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                Core80.load(path, backend="py")

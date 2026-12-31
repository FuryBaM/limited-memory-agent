from copy import deepcopy
import json
from unittest import TestCase, skipUnless

from build_v84_notebook import ROOT, notebook
from diagnose_v78 import chain
from diagnose_v84 import changes, intervene, literal_questions, phrase_id, trial, summary
from mara.language80 import Contact, LocalLanguage
from mara.tensor_backend import LIB


class Diagnostics84(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v84.ipynb"
        self.assertLess(path.stat().st_size,1_000_000)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),str(path),"exec")

    def test_nibbles(self):
        self.assertEqual(changes(b"\x1f\x01",b"\x2e\x00"),dict(increased=1,decreased=2))

    def test_literal_omits_target(self):
        for seed in range(20):
            lines,qs = chain(seed)
            literal = literal_questions(lines,qs)
            self.assertEqual(len(literal),2)
            self.assertNotEqual(phrase_id(qs[0][0]),phrase_id(qs[1][0]))
            for prompt,(_,answer) in zip(literal,qs):
                self.assertNotIn(answer,prompt)
                self.assertIn(prompt[4:-1]+" "+answer+".",lines)

    def test_matched_slot_and_contacts(self):
        old = LocalLanguage()
        old.traces[100] = (9,3)
        old.contacts[100] = Contact(1.4,.3)
        late = LocalLanguage()
        late.traces = {i+1:(1,2) for i in range(late.trace_capacity)}
        late.contacts = {i:Contact() for i in late.traces}
        for mode in ("one","neutral","remove"):
            clone = deepcopy(late)
            self.assertEqual(intervene(clone,old,100,mode),1)
            self.assertEqual(clone.contacts.keys(),clone.traces.keys())
            self.assertLessEqual(len(clone.traces),clone.trace_capacity)
            self.assertEqual(100 in clone.traces,mode!="remove")
            if mode!="remove":
                self.assertEqual(clone.contacts[100].gain,1.4 if mode=="one" else 1.)
                clone.contacts[100].gain = .5
        self.assertEqual(old.contacts[100].gain,1.4)
        self.assertIn(1,late.traces)

    def test_weights_only(self):
        old,late = LocalLanguage(),LocalLanguage()
        old.context[0],old.weights[0] = 22,11
        late.traces[1] = (2,1)
        late.contacts[1] = Contact()
        intervene(late,old,1,"weights")
        self.assertEqual((late.context[0],late.weights[0]),(22,11))
        self.assertEqual(late.traces,{1:(2,1)})
        late.context[0] = 0
        self.assertEqual(old.context[0],22)
        with self.assertRaises(ValueError):
            intervene(late,old,1,"other")

    @skipUnless(LIB.is_file(),"build libmara first")
    def test_paired_run(self):
        run = trial(0)
        s = summary([run])
        self.assertEqual(s["total"],2)
        self.assertLessEqual(s["peak"],200)
        self.assertEqual(s["decreased"],0)
        for arm in ("before","idle","one","neutral","literal"):
            self.assertEqual(s["arms"][arm]["predicted"],2)
        for arm in ("late","weights","remove","knockout"):
            self.assertEqual(s["arms"][arm]["predicted"],0)
        for p in run["probes"]:
            self.assertEqual(p["arms"]["one"]["removed"],p["arms"]["remove"]["removed"])
            self.assertEqual(len(p["curve"]),7)
            self.assertTrue(all(r["slots"]<=24 for r in p["arms"].values()))
        json.dumps(run,allow_nan=False)

    def test_disjoint_mask_preserves_size_and_heat(self):
        from probe_mask84 import isolated_mask
        layer = LocalLanguage()
        layer.traces = {1:(3,9),2:(7,10)}
        isolated_mask(layer,1)
        mask,heat = layer.traces[1]
        self.assertEqual((mask.bit_count(),heat,mask&7),(2,9,0))
        self.assertEqual(layer.traces[2],(7,10))

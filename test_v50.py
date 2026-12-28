import json
from unittest import TestCase

from build_v50_notebook import ROOT, notebook
from diagnose_v50 import ARMS, EXPOSURES, curriculum, evaluate


class PairedTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate([5017])
        cls.arms = cls.report["pairs"][0]["arms"]

    def test_novel_probes(self):
        train, tests, (_, new) = curriculum(5017)
        for task in ("bridge", "transfer", "unsupported"):
            for sid, prompt, target in tests[task]:
                self.assertNotIn(prompt, train[sid])
        self.assertNotIn(new, train["change"])
        self.assertNotIn(tests["transfer"][0][2], train["transfer"])
        self.assertNotEqual(curriculum(5017), curriculum(5018))

    def test_interventions(self):
        rest = {a:self.arms[a]["rest"] for a in ARMS}
        self.assertGreater(rest["active"]["field_cost"], 0.)
        self.assertGreater(rest["active"]["facilitation"], 0.)
        self.assertEqual(rest["off"]["field_cost"], 0.)
        self.assertEqual(rest["matched"]["field_cost"], 0.)
        self.assertGreater(rest["fixed"]["field_cost"], 0.)
        self.assertEqual(rest["fixed"]["facilitation"], 0.)
        for name in ("fixed","matched"):
            for key in ("energy","depth","charged"):
                self.assertEqual(rest[name][key], rest["active"][key])

    def test_scoring_before_update(self):
        for trial in self.arms.values():
            curve = trial["change"]["curve"]
            self.assertEqual([r["seen"] for r in curve], list(range(EXPOSURES+1)))
            self.assertFalse(curve[0]["correct"])
            self.assertNotIn("error", curve[-1])
            self.assertTrue(all(0 <= r["error"] <= 1 for r in curve[:-1]))
            hits = [r["correct"] for r in curve]
            starts = [i for i in range(EXPOSURES) if hits[i] and hits[i+1]]
            self.assertEqual(trial["change"]["first_pair"], next(iter(starts),None))

    def test_counts(self):
        for arm, s in self.report["summary"].items():
            for k in ("bridge","conflict","transfer","unsupported"):
                self.assertEqual(s[k]["total"], sum(s[k][x] for x in ("correct","wrong","silent")))
                self.assertEqual(s[k]["total"], len(self.arms[arm][k]))
            self.assertEqual(s["unsupported"]["wrong"],
                             sum(bool(r["answer"]) for r in self.arms[arm]["unsupported"]))
        for control, tasks in self.report["active_vs"].items():
            for task, row in tasks.items():
                self.assertEqual(sum(row.values()), len(self.arms[control][task]))

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT/"kaggle_v50.ipynb").read_text()))
        for cell in notebook()["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "v50", "exec")

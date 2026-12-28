import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v56_notebook import ROOT, notebook
from diagnose_v49 import evidence
from diagnose_v56 import fresh, state
from mara.dialogue55 import available
from mara.dialogue56 import Core56, transitions
from mara.tensor_backend import LIB


@skipUnless(LIB.is_file(), "build libmara first")
class RestTests(TestCase):
    def test_step_and_speaker_parity(self):
        for fmt in ("mixed", "int4", "int4_sr", "fp16"):
            agents = [fresh(42, fmt, m, 101) for m in ["v55", *available()]]
            for c in agents:
                for speaker, phrase in (("A","дом звук лай"), ("B","дом звук шум")):
                    for w in phrase.split():
                        c.hear(w, speaker)
                self.assertEqual({r.speaker for r in transitions(c.associative)}, {"A","B"})
            for dt in (.099999999, .000000001, .3, .6, 2.7):
                for c in agents:
                    c.advance(dt)
                for c in agents[1:]:
                    self.assertEqual(state(agents[0]), state(c), (fmt,c.simd,dt))

    def test_empty_and_clock(self):
        core = fresh()
        ref = fresh(simd="v55")
        for value in (-1, True, 2**63, .1):
            with self.assertRaises(ValueError):
                core.advance_ns(value)
        core.advance(80)
        ref.advance(80)
        self.assertEqual(state(core), state(ref))

    def test_silence_and_chunking(self):
        a,b = (fresh(5100,"int4_sr") for _ in range(2))
        for c in (a,b):
            for word in "лес звук шум дом звук лай".split():
                c.hear(word)
        before = evidence(a), a.memory.clock
        a.advance(7)
        for _ in range(70):
            b.advance(.1)
        self.assertEqual(before, (evidence(a),a.memory.clock))
        self.assertEqual(state(a),state(b))

    def test_snapshot_resume(self):
        with TemporaryDirectory() as tmp:
            for ext in ("json","safetensors"):
                ref = fresh(5100,"int4_sr","v55",303)
                for word in "дом звук лай дом звук шум".split():
                    ref.hear(word)
                ref.advance(1.37)
                path = Path(tmp)/("state."+ext)
                ref.save(path)
                restored = Core56.load(path,backend="py")
                ref.advance(2.63)
                restored.advance(2.63)
                self.assertEqual(state(ref),state(restored))
                restored.save(path)
                self.assertEqual(Core56.load(path,backend="py").dump_internal(),ref.dump_internal())

    def test_frozen_and_other_formats(self):
        for fmt in ("mixed","fp32","int8","fp4"):
            a,b = fresh(42,fmt,"v55"),fresh(42,fmt)
            for c in (a,b):
                c.hear("а")
                c.hear("б")
                c.field.plastic_frozen = fmt=="mixed"
                c.advance(1)
            self.assertEqual(state(a),state(b))


class NotebookTests(TestCase):
    def test_document(self):
        path = ROOT/"kaggle_v56.ipynb"
        self.assertLess(path.stat().st_size,1000000)
        self.assertEqual(json.loads(path.read_text()),notebook())
        for c in notebook()["cells"]:
            if c["cell_type"]=="code":
                compile("".join(c["source"]),"v56","exec")

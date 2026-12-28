import ctypes as C
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from build_v58_notebook import ROOT, notebook
from diagnose_v58 import fresh, fixture
from mara.dialogue55 import available, select
from mara.dialogue56 import Rhythm
from mara.dialogue58 import Chunks58, Core58, native58, control
from mara.tensor_backend import LIB, check


def advance_rng(x):
    x ^= x>>12
    x ^= (x<<25) & (2**64-1)
    return x ^ (x>>27)


@skipUnless(LIB.is_file(),"build libmara first")
class SparseTests(TestCase):
    def test_exact_nibbles_and_stream(self):
        for mode in available():
            x = (C.c_double*32)(7,*[(-1)**i*(i%7+(i%16)/16) for i in range(1,32)])
            out = C.create_string_buffer(20)
            seed = C.c_uint64(117)
            check(native58().mara_sr4(select(mode),x,out,C.byref(seed)))
            a = advance_rng(117)
            b = advance_rng(a)
            self.assertEqual(seed.value,b)
            for i,v in enumerate(x):
                word = (a,b)[i//16]*2685821657736338717
                draw = (word>>(4*(i%16)))&15
                q = int(abs(v))+(abs(v)%1>(draw+.5)/16)
                code = sum(((out.raw[4+4*j+i//8]>>(i%8))&1)<<j for j in range(4))
                self.assertEqual(code,q+8*(v<0))
            check(native58().mara_sr4(select(mode),(C.c_double*32)(),out,C.byref(seed)))
            self.assertEqual(seed.value,advance_rng(advance_rng(b)))
            self.assertEqual(out.raw,bytes(20))

    def test_all_cooling(self):
        rows,weights,basis = fixture(19)
        c = control(57,16,2)
        for r in rows:
            r.cooldown = 2
            r.projection = None
            r.block[:] = [None]*3
        before = bytes(weights)
        s = Rhythm(energy=.8)
        check(native58().mara_rest58(0,2,19,C.byref(s),rows,(C.c_double*38)(),C.byref(c)))
        self.assertEqual((c.skipped,c.winners,c.rng,c.reads,c.writes),(38,0,57,0,0))
        self.assertEqual(bytes(weights),before)
        self.assertFalse(any(r.cooldown for r in rows))

    def test_winners_and_isolation(self):
        rows,w,basis = fixture(203)
        before = bytes(w)
        c,s = control(1,16,2),Rhythm(energy=.8,plasticity=1,spread=1)
        check(native58().mara_rest58(0,1,203,C.byref(s),rows,(C.c_double*203)(),C.byref(c)))
        self.assertEqual((c.winners,c.writes),(14,42))
        for i,r in enumerate(rows):
            self.assertEqual(r.cooldown,2*r.won)
            self.assertEqual(bool(r.won),before[60*i:60*i+60]!=w.raw[60*i:60*i+60])
        self.assertEqual(sum(r.won for r in rows[200:]),1)

    def test_bank(self):
        bank = Chunks58(count=2)
        x = [1.]*32
        before = bank.weights.raw
        winner,_ = bank.respond(x,True)
        other = 1-winner
        self.assertEqual(before[20*other:20*other+20],bank.weights.raw[20*other:20*other+20])
        self.assertEqual(bank.respond(x,True)[0],other)
        self.assertEqual(bank.control.skipped,1)
        saved = bank.weights.raw,bank.control.rng,list(bank.cooldown)
        self.assertIsNone(bank.respond(x)[0])
        self.assertEqual(bank.control.reads,0)
        self.assertEqual(saved,(bank.weights.raw,bank.control.rng,list(bank.cooldown)))
        self.assertIsNone(bank.respond(x,True)[0])
        self.assertEqual(bank.control.writes,0)
        self.assertEqual(bank.respond(x)[0],winner)

    def test_cross_isa_and_chunking(self):
        states = []
        for mode in available():
            c = fresh(simd=mode)
            for w in "дом звук лай дом звук шум".split():
                c.hear(w)
            if mode=="scalar":
                for _ in range(11):
                    c.advance(.1)
            else:
                c.advance(1.1)
            states.append((c.dump_internal(),c.chemistry.dump(),c.associative.semantic.dump()))
        for s in states:
            self.assertEqual(s,states[0])

    def test_restart(self):
        c = fresh(stride=2,hold=3)
        for word in "лес звук шум дом звук лай".split():
            c.hear(word)
        c.advance(.77)
        with TemporaryDirectory() as tmp:
            for ext in ("json","safetensors"):
                p = Path(tmp)/("state."+ext)
                c.save(p)
                other = Core58.load(p,backend="py")
                self.assertEqual(c.dump_internal(),other.dump_internal())
                c.advance(2.11)
                other.advance(2.11)
                self.assertEqual(c.hear("дом"),other.hear("дом"))
                self.assertEqual(c.dump_internal(),other.dump_internal())

    def test_invalid_control(self):
        for args in ((0,1,1),(1,0,1),(1,1,-1)):
            with self.assertRaises(ValueError):
                control(*args)


class NotebookTests(TestCase):
    def test_notebook(self):
        path = ROOT/"kaggle_v58.ipynb"
        self.assertLess(path.stat().st_size,1000000)
        self.assertEqual(json.loads(path.read_text()),notebook())
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),"v58","exec")

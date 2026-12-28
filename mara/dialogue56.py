"""V56. Native 100 ms steps batched up to the next maintenance boundary."""
from array import array
import ctypes as C
from functools import lru_cache
from random import Random

from .dialogue46 import Core46
from .dialogue48 import SECOND, STEP
from .dialogue51 import HypothesisField, normalize, transitions
from .dialogue53 import Packed, storage
from .dialogue54 import Sliced
from .dialogue55 import Core55, kernels
from .field import digest
from .tensor_backend import check

CHEM = "dopamine noradrenaline serotonin acetylcholine cortisol adenosine progress sleep_depth".split()
VECTORS = ("origin", "hypothesis", "inhibition")


class Rhythm(C.Structure):
    _fields_ = [(k, C.c_double) for k in (
        "energy", *CHEM, "persistence", "spread", "plasticity", "replay",
        "conflict", "inner_cost", "hypothesis_cost")] + [("enabled", C.c_int), ("used", C.c_int)]


class Transition(C.Structure):
    _fields_ = ([(k, C.c_int) for k in ("speaker", "cue", "dest", "inhibit")]
                + [("strength", C.c_double), ("salience", C.c_double), ("inner", C.c_double*4)]
                + [(k, C.c_double*32) for k in ("projection", *VECTORS)]
                + [("blocks", C.c_ubyte*64*3)])


@lru_cache
def native_rest():
    fn = kernels().mara_rest
    fn.argtypes = [C.c_int]*4 + [C.POINTER(Rhythm), C.POINTER(Transition), C.c_void_p, C.c_void_p]
    return fn


def prepare(core, rows):
    speakers, nodes = {}, {}
    buf = (Transition*len(rows))()
    for r, b in zip(rows, buf):
        b.speaker = speakers.setdefault(r.speaker, len(speakers))
        b.cue = nodes.setdefault((r.speaker, r.cue), len(nodes))
        b.dest = nodes.setdefault((r.speaker, normalize(r.value)), len(nodes))
        b.strength, b.salience, b.inner[:] = r.strength, r.salience, r.inner
        b.inhibit = bool(r.inhibition)
        key = (core.synaptic.seed, r.cue)
        if getattr(r, "_origin_key", None) != key:
            r._origin_vector = HypothesisField(core, r.speaker, r.cue).encode(r.cue)
            r._origin_key = key
        b.projection[:] = r._origin_vector
        for name in VECTORS:
            v = getattr(r, name)
            if v:
                getattr(b, name)[:] = tuple(v)
    return buf


class Core56(Core55):
    def _run_rest(self, *args):
        return native_rest()(*args)

    def _batch(self, first, count):
        rows = transitions(self.associative)
        buf = prepare(self, rows)
        c, cfg = self.chemistry, self.dynamics
        state = Rhythm(self.energy, *(getattr(c, k) for k in CHEM), c.persistence,
                       cfg.spread, cfg.plasticity, cfg.replay, enabled=c.enabled)
        noise = array("d")
        for index in range(first, first+count):
            rng = Random(digest(self.field.seed, index))
            noise.extend(rng.uniform(-cfg.noise, cfg.noise) for _ in rows)

        mode = storage(self.precision, "origin")
        width, packed = (64, Packed) if mode == "fp16" else (20, Sliced)
        draws = array("d")
        if self.rounding:
            # Speculate on nonzero blocks. Only commit draws used by V54 pack.
            rng = Random(0)
            rng.setstate(self.rounding.getstate())
            size = count*32*sum(2+b.inhibit for b in buf)
            draws.extend(rng.random() for _ in range(size))
        check(self._run_rest(self.isa, count, len(rows), 16 if width == 64 else 4,
                            C.byref(state), buf, noise.buffer_info()[0], draws.buffer_info()[0]))
        if self.rounding:
            if state.used == len(draws):
                self.rounding.setstate(rng.getstate())
            else:
                for _ in range(state.used):
                    self.rounding.random()
        self.field.energy = state.energy
        c.rpe = None
        for k in CHEM:
            setattr(c, k, getattr(state, k))
        self.conflict = state.conflict
        self.inner_cost, self.hypothesis_cost = state.inner_cost, state.hypothesis_cost
        for r, b in zip(rows, buf):
            r.inner = tuple(b.inner)
            for j in range(2+b.inhibit):
                setattr(r, VECTORS[j], packed(mode, bytes(b.blocks[j])[:width]))

    def advance_ns(self, delta):
        if (self.precision not in ("mixed", "fp16", "int4", "int4_sr")
                or self.field.frozen or self.associative.frozen or self.field.plastic_frozen):
            return super().advance_ns(delta)
        if type(delta) is not int or delta < 0 or self.elapsed_ns+delta >= 2**63:
            raise ValueError("invalid elapsed nanoseconds")
        end = self.elapsed_ns+delta
        index = self.elapsed_ns//STEP
        period = SECOND//STEP
        while index < end//STEP:
            if self.idle.previous_energy is None:
                self.idle.previous_energy = self.energy
            count = min(period-index%period, end//STEP-index)
            self._batch(index+1, count)
            index += count
            if index % period == 0:
                Core46.tick_idle(self)
                self._consolidate()
        self.elapsed_ns = end

"""V63. Bounded evidence and sleep-dependent consolidation of V62 synapses."""
import ctypes as C
from functools import lru_cache

from .dialogue59 import Core59
from .dialogue61 import Chunks61
from .dialogue62 import Chunks62, Core62, Links, check, native62

Q = 32768


class Evidence(C.Structure):
    _fields_ = [("stable", C.c_uint16*64), ("pending", C.c_uint16*64)]

    def state(self):
        return dict(stable=list(self.stable),pending=list(self.pending))

    def restore(self,data,links):
        if type(data)!=dict or data.keys()!=self.state().keys():
            raise ValueError("invalid evidence fields")
        for values in data.values():
            if (type(values)!=list or len(values)!=64 or
                    any(type(x)!=int or not 0<=x<=Q for x in values)):
                raise ValueError("invalid evidence vector")
        weights = [w for row in links.matrix() for w in row]
        for w,a,b in zip(weights,data["stable"],data["pending"]):
            if a+b>Q or (not w and a+b):
                raise ValueError("unbacked evidence")
        self.stable[:] = data["stable"]
        self.pending[:] = data["pending"]


@lru_cache
def native63():
    lib = native62()
    args = [C.POINTER(Links),C.POINTER(Evidence),C.c_int]
    lib.mara_links63_observe.argtypes = [*args,C.c_float]
    lib.mara_links63_idle.argtypes = [*args,C.POINTER(C.c_float)]
    lib.mara_rest63.argtypes = [*lib.mara_rest59.argtypes,C.POINTER(C.c_float)]
    return lib


class Chunks63(Chunks62):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.evidence = Evidence()

    def observe(self,winner,modulation=1.):
        if type(winner)!=int or not 0<=winner<8 or not 0<=modulation<=1:
            raise ValueError("invalid winner or modulation")
        check(native63().mara_links63_observe(self.links,self.evidence,winner,modulation))

    def decay(self,ticks,depths=None):
        # Standalone banks default to quiet wakefulness. Core63 supplies rhythm.
        if type(ticks)!=int or not 0<=ticks<2**31:
            raise ValueError("invalid ticks")
        if depths is not None and (not isinstance(depths,C.Array) or
                depths._type_ is not C.c_float or len(depths)!=ticks):
            raise ValueError("one float32 depth per tick required")
        check(native63().mara_links63_idle(self.links,self.evidence,ticks,depths))
        Chunks61.decay(self,ticks)

    def strengths(self):
        return [(i,j,w,self.evidence.stable[8*i+j]/Q,self.evidence.pending[8*i+j]/Q)
                for i,row in enumerate(self.links.matrix()) for j,w in enumerate(row) if w]


class Core63(Core62):
    def _make_bank(self):
        return Chunks63(self.field.seed,simd=self.simd,regime=self.regime)

    def advance_ns(self,delta):
        # The per-batch hooks below already advance all banks. Skip V60's
        # aggregate decay, which only knows the final depth of the interval.
        return Core59.advance_ns(self,delta)

    def _run_sparse(self,isa,count,*args):
        depths = (C.c_float*count)()
        rc = native63().mara_rest63(isa,count,*args,self.flags,depths)
        if not rc:
            for b in self.banks.values():
                b.decay(count,depths)
        return rc

    def _single_depth(self):
        if not (self.field.frozen or self.associative.frozen or self.field.plastic_frozen):
            depths = (C.c_float*1)(self.chemistry.sleep_depth)
            for b in self.banks.values():
                b.decay(1,depths)

    def _batch(self,first,count):
        if self.precision=="int4_sr":
            return super()._batch(first,count)
        for t in range(first,first+count):
            super()._batch(t,1)
            self._single_depth()

    def _step(self,index):
        super()._step(index)
        self._single_depth()

    def dump_internal(self):
        return dict(version=63,base=super().dump_internal(),
                    evidence={sid:b.evidence.state() for sid,b in self.banks.items()})

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=63:
            return super().restore_internal(data)
        if (set(data)!={"version","base","evidence"} or type(data["base"])!=dict or
                data["base"].get("version")!=62 or type(data["evidence"])!=dict):
            raise ValueError("invalid V63 snapshot")
        super().restore_internal(data["base"])
        if data["evidence"].keys()!=self.banks.keys():
            raise ValueError("evidence owners do not match")
        for sid,b in self.banks.items():
            b.evidence.restore(data["evidence"][sid],b.links)

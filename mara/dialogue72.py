"""Controlled winner noise and quantization for the eight resident prototypes."""
import ctypes as C
from functools import lru_cache

from .dialogue61 import native61
from .dialogue64 import Chunks64
from .dialogue71 import Core71


@lru_cache
def native72():
    lib = native61()
    lib.mara_context72.argtypes = [*lib.mara_context61.argtypes,C.POINTER(C.c_float)]
    lib.mara_context72.restype = C.c_int
    return lib


class Chunks72(Chunks64):
    def __init__(self,*args,stochastic=True,regime="fatigue",**kw):
        super().__init__(*args,regime=regime,**kw)
        self.stochastic = stochastic
        self.drive = None

    def _step(self,isolated,*args):
        if isolated or self.regime not in ("off","fatigue"):
            return super()._step(isolated,*args)
        state = self.excitation if self.regime=="fatigue" else None
        return native72().mara_context72(*args,state,int(self.stochastic),self.drive)

    def observe_vector(self,vector,drive):
        if self.regime not in ("off","fatigue"):
            raise ValueError("rank drive requires off or fatigue")
        if len(drive)!=8 or any(type(x) not in (int,float) or not -1<=x<=1 for x in drive):
            raise ValueError("expected eight bounded perturbations")
        self.drive = (C.c_float*8)(*drive)
        try:
            return self.respond(vector,learn=True)
        finally:
            self.drive = None


class Core72(Core71):
    def __init__(self,*args,stochastic=True,regime="fatigue",**kw):
        if type(stochastic)!=bool or regime not in ("off","fatigue"):
            raise ValueError("invalid prototype settings")
        self.stochastic = stochastic
        super().__init__(*args,regime=regime,**kw)

    def _make_bank(self):
        return Chunks72(self.field.seed,simd=self.simd,regime=self.regime,
                        mode=self.mode,amplitude=self.amplitude,stochastic=self.stochastic)

    def dump_internal(self):
        return dict(version=72,base=super().dump_internal(),stochastic=self.stochastic)

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=72:
            return super().restore_internal(data)
        if (set(data)!={"version","base","stochastic"} or type(data["base"])!=dict
                or data["base"].get("version")!=71 or type(data["stochastic"])!=bool):
            raise ValueError("invalid V72 snapshot")
        self.stochastic = data["stochastic"]
        super().restore_internal(data["base"])
        for bank in self.banks.values():
            bank.stochastic = self.stochastic

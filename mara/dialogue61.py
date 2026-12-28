"""V61. Short-lived excitability on top of the winner trace of V60-B."""
import ctypes as C
from functools import lru_cache

from .dialogue60 import Chunks60, Core60, COUNT, check, native60

REGIMES = ("fixed", "off", "fatigue", "both")


class Excitation(C.Structure):
    _fields_ = [("fatigue", C.c_float), ("facilitation", C.c_float)]


@lru_cache
def native61():
    lib = native60()
    lib.mara_context61.argtypes = [*lib.mara_context60.argtypes, C.POINTER(Excitation), C.c_int]
    lib.mara_decay61.argtypes = [C.POINTER(Excitation), C.c_int, C.c_int]
    return lib


class Chunks61(Chunks60):
    def __init__(self, seed=57, count=COUNT, simd="auto", regime="both", **kwargs):
        if regime not in REGIMES:
            raise ValueError("invalid excitability regime")
        super().__init__(seed, count, simd=simd, hold=2 if regime=="fixed" else 0,
                         variant="B", **kwargs)
        self.regime = regime
        self.excitation = (Excitation * count)()

    def _step(self, isolated, *args):
        if isolated or self.regime in ("fixed", "off"):
            return super()._step(isolated, *args)
        return native61().mara_context61(*args, self.excitation, self.regime=="both")

    def decay(self, ticks):
        super().decay(ticks)
        if self.regime in ("fatigue", "both"):
            check(native61().mara_decay61(self.excitation, len(self.excitation), min(512,ticks)))

    def reset(self):
        super().reset()
        self.excitation = type(self.excitation)()

    def state(self):
        return dict(super().state(), fatigue=[r.fatigue for r in self.excitation],
                    facilitation=[r.facilitation for r in self.excitation])

    def restore(self, data):
        if type(data)!=dict or data.keys()!=self.state().keys():
            raise ValueError("invalid V61 bank")
        for name in ("fatigue", "facilitation"):
            values = data[name]
            enabled = self.regime=="both" or (self.regime=="fatigue" and name=="fatigue")
            if (type(values)!=list or len(values)!=len(self.excitation) or
                    any(type(x) not in (int,float) or not 0<=x<=int(enabled) for x in values)):
                raise ValueError("invalid "+name)
        super().restore(data)
        for i, row in enumerate(self.excitation):
            row.fatigue = data["fatigue"][i]
            row.facilitation = data["facilitation"][i]


class Core61(Core60):
    def __init__(self, *args, regime="both", **kwargs):
        if regime not in REGIMES:
            raise ValueError("invalid excitability regime")
        self.regime = regime
        super().__init__(*args, variant="B", **kwargs)

    def _make_bank(self):
        return Chunks61(self.field.seed, simd=self.simd, regime=self.regime)

    def dump_internal(self):
        return dict(version=61, regime=self.regime, base=super().dump_internal())

    def restore_internal(self, data):
        if isinstance(data,dict) and data.get("version")==61:
            if (set(data)!={"version","regime","base"} or data["regime"] not in REGIMES or
                    type(data["base"])!=dict or data["base"].get("version")!=60 or
                    data["base"].get("variant")!="B"):
                raise ValueError("invalid V61 snapshot")
            self.regime = data["regime"]
            return super().restore_internal(data["base"])
        if isinstance(data,dict) and data.get("version")==60:
            # Validate with V60's original rules before migrating learned weights.
            Core60.restore_internal(self, self._upgrade(data))
            return
        super().restore_internal(data)

    def _upgrade(self, data):
        from .dialogue60 import MODES
        if (data.get("variant") not in MODES or type(data.get("banks"))!=dict or
                not data["banks"].keys()<=self.memory.speakers.keys()):
            raise ValueError("invalid V60 banks")
        banks = {}
        for sid, payload in data["banks"].items():
            old = Chunks60(variant=data["variant"])
            old.restore(payload)
            old.reset()
            banks[sid] = dict(old.state(), fatigue=[0.]*COUNT, facilitation=[0.]*COUNT)
        return dict(data, variant="B", banks=banks)

"""V64. Spontaneous drive, independent of learning and forgetting."""
import ctypes as C
import hashlib
import os
from functools import lru_cache

from .dialogue61 import Chunks61
from .dialogue63 import Chunks63, Core63, Evidence, Links, native63, check

MODES = ("off","seeded","entropy","adaptive")
FloatPtr = C.POINTER(C.c_float)


class Noise(C.Structure):
    _fields_ = [("rng", C.c_uint64), ("phase", C.c_uint32)]


@lru_cache
def native64():
    lib = native63()
    lib.mara_entropy64.argtypes = [C.POINTER(C.c_uint64),C.c_int]
    lib.mara_links64_idle.argtypes = [
        C.POINTER(Links),C.POINTER(Evidence),C.c_int,FloatPtr,C.POINTER(Noise),
        C.c_float,FloatPtr,C.POINTER(C.c_uint64),C.c_int,FloatPtr]
    lib.mara_rest64.argtypes = [*lib.mara_rest63.argtypes,FloatPtr]
    return lib


def entropy_words(n):
    words = (C.c_uint64*n)()
    count = native64().mara_entropy64(words,n) if n else 0
    if count<n:
        C.memmove(C.addressof(words)+8*count,os.urandom(8*(n-count)),8*(n-count))
    return bytes(words),count


def settings(mode,amplitude):
    if mode not in MODES or type(amplitude) not in (float,int) or not 0<=amplitude<=1:
        raise ValueError("invalid noise configuration")


def stream_seed(seed,stream):
    key = hashlib.blake2b(f"64/{seed}/{stream}".encode(),digest_size=8).digest()
    return int.from_bytes(key,"little") or 1


class Chunks64(Chunks63):
    def __init__(self,seed=57,*,mode="adaptive",amplitude=.03,stream="",**kw):
        settings(mode,amplitude)
        super().__init__(seed,**kw)
        self.mode,self.amplitude = mode,amplitude
        self.noise = Noise(stream_seed(seed,stream),0)

    def word_count(self,ticks):
        return (ticks+(self.noise.phase+63)%64)//64

    def decay(self,ticks,depths=None,*,gains=None,tape=None,capture=False):
        if type(ticks)!=int or not 0<=ticks<2**31:
            raise ValueError("invalid ticks")
        for v in (depths,gains):
            if v is not None and (not isinstance(v,C.Array) or v._type_ is not C.c_float or len(v)!=ticks):
                raise ValueError("one float32 per tick required")
        if self.mode=="adaptive" and gains is None:
            # Standalone bank, unit energy and zero fatigue/stress.
            if depths is not None:
                gains = (C.c_float*ticks)(*(.35+.65*d for d in depths))
        count = self.word_count(ticks) if self.mode=="entropy" else 0
        if tape is None:
            tape = entropy_words(count)[0] if count else b""
        if type(tape)!=bytes or len(tape)!=8*count:
            raise ValueError("wrong entropy tape length")
        words = (C.c_uint64*count).from_buffer_copy(tape) if count else None
        out = (C.c_float*(8*ticks))() if capture else None
        check(native64().mara_links64_idle(self.links,self.evidence,ticks,depths,self.noise,
              0 if self.mode=="off" else self.amplitude*(.35 if self.mode=="adaptive" and gains is None else 1),
              gains if self.mode=="adaptive" else None,words,count,out))
        Chunks61.decay(self,ticks)
        return out


class Core64(Core63):
    def __init__(self,*args,mode="adaptive",amplitude=.03,**kw):
        settings(mode,amplitude)
        self.mode,self.amplitude = mode,amplitude
        super().__init__(*args,**kw)

    def _make_bank(self):
        return Chunks64(self.field.seed,simd=self.simd,regime=self.regime,
                        mode=self.mode,amplitude=self.amplitude)

    def bank(self,sid):
        new = sid not in self.banks
        b = super().bank(sid)
        if b and new:
            b.noise.rng = stream_seed(self.field.seed,sid)
        return b

    def _replay_depths(self,depths):
        pass

    def _run_sparse(self,isa,count,*args):
        depths,gains = (C.c_float*count)(),(C.c_float*count)()
        rc = native64().mara_rest64(isa,count,*args,self.flags,depths,gains)
        if not rc:
            self._replay_depths(depths)
            for b in self.banks.values():
                b.decay(count,depths,gains=gains)
        return rc

    def _single_depth(self):
        if not (self.field.frozen or self.associative.frozen or self.field.plastic_frozen):
            c = self.chemistry
            d = (C.c_float*1)(c.sleep_depth)
            g = (C.c_float*1)(self.energy*(.35+.65*c.sleep_depth)/(1+c.adenosine+c.cortisol))
            for b in self.banks.values():
                b.decay(1,d,gains=g)

    def dump_internal(self):
        return dict(version=64,base=super().dump_internal(),mode=self.mode,amplitude=self.amplitude,
                    noise={sid:[b.noise.rng,b.noise.phase] for sid,b in self.banks.items()})

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=64:
            super().restore_internal(data)
            for sid,b in self.banks.items():
                b.noise.rng = stream_seed(self.field.seed,sid)
            return
        if (set(data)!={"version","base","mode","amplitude","noise"} or
                type(data["base"])!=dict or data["base"].get("version")!=63 or
                type(data["noise"])!=dict):
            raise ValueError("invalid V64 snapshot")
        settings(data["mode"],data["amplitude"])
        self.mode,self.amplitude = data["mode"],data["amplitude"]
        super().restore_internal(data["base"])
        if data["noise"].keys()!=self.banks.keys():
            raise ValueError("invalid noise owners")
        for sid,v in data["noise"].items():
            if (type(v)!=list or len(v)!=2 or any(type(i)!=int for i in v) or
                    not 0<v[0]<2**64 or not 0<=v[1]<64):
                raise ValueError("invalid noise stream")
            self.banks[sid].noise = Noise(*v)

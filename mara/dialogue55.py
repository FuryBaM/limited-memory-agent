"""V55: SIMD projections and online updates on persistent V54 planes."""
from array import array
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache

from .dialogue53 import transitions
from .dialogue54 import Core54, Sliced, native
from .tensor_backend import check

NAMES = ("auto", "scalar", "avx2", "avx512", "neon")


@lru_cache
def kernels():
    lib = native()
    i, p = C.c_int, C.c_void_p
    lib.mara_simd_select.argtypes = [i]
    lib.mara_simd_cycle.argtypes = [i,C.c_int64,p,p,p,p]
    lib.mara_simd_project.argtypes = [i,p,p,p]
    lib.mara_simd_adjust.argtypes = [i,p,p,p,C.c_double,p,p,p]
    return lib


def available():
    return [name for i,name in enumerate(NAMES) if i and kernels().mara_simd_select(i)==i]


def select(name):
    mode = kernels().mara_simd_select(NAMES.index(name))
    if mode < 0:
        raise ValueError(f"unsupported SIMD mode {name}")
    return mode


@dataclass(frozen=True)
class Update:
    matrix: Sliced
    x: tuple
    error: tuple
    rate: float


class Matrix(Sliced):
    __slots__ = ("isa",)

    def __init__(self, packed, isa):
        super().__init__(packed.mode, packed.data)
        self.isa = isa

    def matvec(self, x):
        if len(x)!=32 or len(self.data)!=640:
            raise ValueError("invalid matrix dimensions")
        src = array("d", x)
        out = array("d", [0.])*32
        check(kernels().mara_simd_project(self.isa,self.data,src.buffer_info()[0],out.buffer_info()[0]))
        return out

    def adjusted(self, x, error, scale):
        # Defer quantization until compress() so V54 draw order is preserved.
        return Update(self,x,error,scale)

    def apply(self, update, rng):
        x = array("d", update.x)
        error = array("d", update.error)
        if len(x)!=32 or len(error)!=32 or len(self.data)!=640:
            raise ValueError("invalid update dimensions")
        draws = None
        if self.mode=="int4_sr":
            state = rng.getstate()
            draws = array("d", (rng.random() for _ in range(1024)))
        out = C.create_string_buffer(640)
        used = C.c_int()
        check(kernels().mara_simd_adjust(self.isa, self.data, x.buffer_info()[0],
              error.buffer_info()[0], update.rate, out,
              draws.buffer_info()[0] if draws else None, C.byref(used)))
        if draws and used.value != 1024:
            # Empty blocks consume no draws, including after exact cancellation.
            rng.setstate(state)
            for _ in range(used.value):
                rng.random()
        return Matrix(Sliced(self.mode,out.raw),self.isa)


class Core55(Core54):
    def __init__(self,*args,simd="auto",**kwargs):
        super().__init__(*args,**kwargs)
        self.isa = select(simd)

    @property
    def simd(self):
        return NAMES[self.isa]

    def set_simd(self, mode):
        self.isa = select(mode)
        for r in transitions(self.associative):
            if isinstance(r.residual,Sliced):
                r.residual = Matrix(r.residual,self.isa)

    def _pack(self, mode, values):
        if isinstance(values,Update):
            return values.matrix.apply(values,self.rounding)
        packed = super()._pack(mode,values)
        if isinstance(packed,Sliced) and len(packed)==1024:
            return Matrix(packed,self.isa)
        return packed

    def restore_internal(self, data):
        super().restore_internal(data)
        # No CPU-specific flag is persisted in the snapshot.
        self.set_simd(self.simd)

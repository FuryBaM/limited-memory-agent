"""V54: sign-magnitude planes with two independent V53 scales per 64 lanes."""
from array import array
import ctypes as C
from functools import lru_cache
from math import hypot
from random import Random
import sys

from .dialogue53 import Core53
from .precision import Packed
from .hypothesis import dot
from .tensor_backend import check, library


@lru_cache
def native():
    if sys.byteorder != "little":
        raise RuntimeError("bit planes require a little-endian host")
    lib = library()
    ptr = C.c_void_p
    u = C.c_uint64
    lib.mara_slice_pack.argtypes = [ptr, C.c_int, ptr, ptr, ptr]
    lib.mara_slice_read.argtypes = [ptr, C.c_int, ptr, ptr]
    lib.mara_slice_update.argtypes = [ptr, u, u]
    lib.mara_slice_dot.argtypes = [ptr, ptr, ptr]
    return lib


class Sliced(Packed):
    __slots__ = ()

    @classmethod
    def pack(cls, mode, values, rng):
        n = len(values)
        if n not in (32,1024):
            raise ValueError("invalid slice size")
        src = array("d", values)
        draws = None
        count = 0
        if mode == "int4_sr":
            # Match V53's RNG stream: empty blocks consume no random draws.
            draws = array("d", (rng.random() for j in range(0,n,32)
                                if C.c_float(max(map(abs,values[j:j+32]))/7).value
                                for _ in range(32)))
            count = len(draws)
            draws.extend([0.]*(n-count))
        buf = C.create_string_buffer(n//32*20)
        used = C.c_int()
        check(native().mara_slice_pack(src.buffer_info()[0], n,
              draws.buffer_info()[0] if draws else None, buf, C.byref(used)))
        if used.value != count:
            raise ValueError("draw count mismatch")
        return cls(mode, buf.raw)

    @classmethod
    def transpose(cls, packed):
        # Migrate V53 exactly, including the original block scales.
        data = bytearray()
        width = min(len(packed),64)
        stride = width//32*20
        for offset in range(0,len(packed.data),stride):
            acc = [0]*4
            for j in range(width//32):
                pos = offset+20*j
                data.extend(packed.data[pos:pos+4])
                for i in range(32):
                    q = packed.data[pos+4+i//2] >> (4*(i%2))
                    for bit in range(4):
                        acc[bit] |= ((q>>bit)&1) << (32*j+i)
            for plane in acc:
                data.extend(plane.to_bytes(width//8,"little"))
        return cls(packed.mode,bytes(data))

    def dot32(self, x):
        if len(x) != 32 or len(self) != 32:
            raise ValueError("expected 32 lanes")
        src = array("d",x)
        out = C.c_double()
        check(native().mara_slice_read(self.data,32,src.buffer_info()[0],C.byref(out)))
        # Near cancellation the order of summation can flip the sign.
        # A new nonzero block would shift the V53 random stream by 32 draws.
        if abs(out.value) <= 1e-14*hypot(*x):
            return sum(a*b for a,b in zip(self,x))
        return out.value

    def __iter__(self):
        n = len(self)
        buf = array("d", [0.])*n
        check(native().mara_slice_read(self.data,n,None,buf.buffer_info()[0]))
        if n == 32:
            norm = hypot(*buf)
            if norm > 1:
                return iter(tuple(x/norm for x in buf))
        return iter(buf)

    def matvec(self, x):
        if len(x) != 32 or len(self) != 1024:
            raise ValueError("expected 32x32 matrix")
        src = array("d",x)
        out = array("d",[0.])*32
        check(native().mara_slice_read(self.data,1024,src.buffer_info()[0],out.buffer_info()[0]))
        return out


dot.register(Sliced, Sliced.dot32)


class Core54(Core53):
    def __init__(self, *args, rounding_seed=None, **kwargs):
        super().__init__(*args, **kwargs)
        if rounding_seed is not None and self.rounding is not None:
            self.rounding = Random(rounding_seed)

    def _pack(self, mode, values):
        if mode in ("int4", "int4_sr"):
            return Sliced.pack(mode, values, self.rounding)
        return super()._pack(mode, values)

    def dump_internal(self):
        return dict(version=54, state=super().dump_internal())

    def _restore_weights(self, mode, text, values):
        if self._planes and mode in ("int4","int4_sr"):
            return Sliced.restore(mode, text, values)
        return super()._restore_weights(mode, text, values)

    def restore_internal(self, data):
        self._planes = isinstance(data,dict) and data.get("version")==54
        if self._planes:
            if set(data) != {"version","state"}:
                raise ValueError("invalid V54 snapshot")
            super().restore_internal(data["state"])
        else:
            super().restore_internal(data)
            from .dialogue53 import FIELDS, transitions
            for row in transitions(self.associative):
                for key in FIELDS:
                    v = getattr(row,key)
                    if isinstance(v,Packed) and v.mode in ("int4","int4_sr"):
                        setattr(row,key,Sliced.transpose(v))

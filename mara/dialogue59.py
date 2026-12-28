"""V59. Nibbles for resident weights, V58 bit planes at snapshot boundaries."""
import ctypes as C
from functools import lru_cache
from .dialogue58 import Core58, Chunks58, Resident, native58, check


@lru_cache
def native59():
    lib = native58()
    lib.mara_rest59.argtypes = [*lib.mara_rest58.argtypes,C.c_int]
    lib.mara_compete59.argtypes = lib.mara_compete58.argtypes
    lib.mara_convert59.argtypes = [C.c_int,C.c_void_p,C.c_int]
    lib.mara_tanh59.argtypes = [C.c_int,C.c_int,C.c_void_p,C.c_void_p]
    return lib


def convert(buf,to_nibbles=True):
    if C.sizeof(buf)%20:
        raise ValueError("incomplete block")
    check(native59().mara_convert59(C.sizeof(buf)//20,buf,int(to_nibbles)))


class Nibbles(Resident):
    __slots__ = ()

    def __init__(self,data=bytes(20)):
        super().__init__(data)
        convert(self.buf)

    @property
    def data(self):
        # Sliced readers and the existing snapshot codec expect V54 planes.
        buf = C.create_string_buffer(self.buf.raw,20)
        convert(buf,False)
        return buf.raw

    def __deepcopy__(self,memo):
        return Nibbles(self.data)


class Core59(Core58):
    block_type = Nibbles

    def __init__(self,*args,flags=3,**kwargs):
        if type(flags)!=int or not 0<=flags<=3:
            raise ValueError("invalid V59 flags")
        self.flags = flags
        super().__init__(*args,**kwargs)

    def _run_sparse(self,*args):
        return native59().mara_rest59(*args,self.flags)

    def dump_internal(self):
        return dict(version=59,flags=self.flags,base=super().dump_internal())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==59:
            if (set(data)!={"version","base","flags"} or type(data["flags"])!=int
                    or not 0<=data["flags"]<=3):
                raise ValueError("invalid V59 snapshot")
            self.flags = data["flags"]
            data = data["base"]
        super().restore_internal(data)


class Chunks59(Chunks58):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        convert(self.weights)

    def _compete(self,*args):
        return native59().mara_compete59(*args)

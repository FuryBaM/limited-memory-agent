"""Select V57 scratch layout independently of the SIMD backend and snapshot."""
import ctypes as C
from functools import lru_cache

from .dialogue56 import Core56, kernels, native_rest

LAYOUTS = ("v56", "double", "blocked", "combined")


@lru_cache
def native57():
    fn = kernels().mara_rest57
    fn.argtypes = [*native_rest().argtypes, C.c_int]
    return fn


class Core57(Core56):
    def __init__(self, *args, layout="combined", **kwargs):
        self.layout_id = LAYOUTS.index(layout)
        super().__init__(*args, **kwargs)

    def _run_rest(self, *args):
        return native57()(*args, self.layout_id)

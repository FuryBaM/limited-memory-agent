"""Sparse native INT4-SR rest. Packed V54 planes remain resident across ticks."""
from array import array
import ctypes as C
from functools import lru_cache
from random import Random

from .dialogue56 import (Core56, Sliced, CHEM, VECTORS, Rhythm, HypothesisField,
                         kernels, check, digest, transitions, normalize)


class Row(C.Structure):
    _fields_ = ([(k, C.c_int) for k in ("speaker","cue","dest","inhibit","cooldown","won")]
                + [("strength",C.c_double),("salience",C.c_double),("inner",C.c_double*4),
                   ("projection",C.c_void_p),("block",C.c_void_p*3)])


class Control(C.Structure):
    _fields_ = [("rng",C.c_uint64)]+[(k,C.c_int) for k in
                ("stride","hold","skipped","winners","reads","writes")]


@lru_cache
def native58():
    lib = kernels()
    lib.mara_rest58.argtypes = [C.c_int]*3+[C.POINTER(Rhythm),C.POINTER(Row),
                                          C.c_void_p,C.POINTER(Control)]
    lib.mara_sr4.argtypes = [C.c_int,C.c_void_p,C.c_void_p,C.POINTER(C.c_uint64)]
    lib.mara_compete58.argtypes = [C.c_int,C.c_int,C.c_void_p,C.POINTER(C.c_int),
                                   C.c_void_p,C.c_int,C.POINTER(Control),
                                   C.POINTER(C.c_int),C.POINTER(C.c_double)]
    return lib


class Resident(Sliced):
    """Address-stable storage. Only legacy readers materialize immutable bytes."""
    __slots__ = ("buf",)

    def __init__(self, data=bytes(20)):
        if len(data)!=20:
            raise ValueError("bad INT4 block")
        self.mode = "int4_sr"
        self.buf = C.create_string_buffer(data,20)

    @property
    def data(self):
        return self.buf.raw

    def __deepcopy__(self,memo):
        return Resident(self.data)

    def __len__(self):
        return 32


def control(seed,stride,hold):
    if (type(seed) is not int or not 0<seed<2**64 or type(stride) is not int
            or not 1<=stride<=1000000 or type(hold) is not int or not 0<=hold<=10000):
        raise ValueError("invalid sparse settings")
    return Control(seed,stride,hold)


class Core58(Core56):
    block_type = Resident

    def _run_sparse(self,*args):
        return native58().mara_rest58(*args)

    def __init__(self,*args,precision="int4_sr",rounding_seed=None,stride=16,hold=2,**kwargs):
        super().__init__(*args,precision=precision,rounding_seed=rounding_seed,**kwargs)
        seed = self.field.seed if rounding_seed is None else rounding_seed
        self.sparse = control(Random(seed).getrandbits(64) or 1,stride,hold)

    def _pack(self, mode, values):
        v = super()._pack(mode,values)
        return self.block_type(v.data) if mode=="int4_sr" and len(v)==32 else v

    def _batch(self,first,count):
        if self.precision!="int4_sr":
            return super()._batch(first,count)
        rows = transitions(self.associative)
        buf = (Row*len(rows))()
        speakers, nodes, refs = {}, {}, []
        for r,b in zip(rows,buf):
            b.speaker = speakers.setdefault(r.speaker,len(speakers))
            b.cue = nodes.setdefault((r.speaker,r.cue),len(nodes))
            b.dest = nodes.setdefault((r.speaker,normalize(r.value)),len(nodes))
            b.cooldown = getattr(r,"_cooldown",0)
            b.strength,b.salience,b.inner[:] = r.strength,r.salience,r.inner
            b.inhibit = bool(r.inhibition)
            key = (self.synaptic.seed,r.cue)
            if getattr(r,"_projection_key",None)!=key:
                v = HypothesisField(self,r.speaker,r.cue).encode(r.cue)
                r._projection = (C.c_double*32)(*v)
                r._projection_key = key
            b.projection = C.addressof(r._projection)
            blocks = []
            for j in range(2+b.inhibit):
                v = getattr(r,VECTORS[j])
                block = v if isinstance(v,self.block_type) else self.block_type(v.data) if v else self.block_type()
                blocks.append(block)
                b.block[j] = C.addressof(block.buf)
            refs.append(blocks)
        c,cfg = self.chemistry,self.dynamics
        state = Rhythm(self.energy,*(getattr(c,k) for k in CHEM),c.persistence,
                       cfg.spread,cfg.plasticity,cfg.replay,enabled=c.enabled)
        noise = array("d")
        for index in range(first,first+count):
            rng = Random(digest(self.field.seed,index))
            noise.extend(rng.uniform(-cfg.noise,cfg.noise) for _ in rows)
        check(self._run_sparse(self.isa,count,len(rows),C.byref(state),buf,
                                     noise.buffer_info()[0],C.byref(self.sparse)))
        self.field.energy = state.energy
        c.rpe = None
        for k in CHEM:
            setattr(c,k,getattr(state,k))
        self.conflict = state.conflict
        self.inner_cost,self.hypothesis_cost = state.inner_cost,state.hypothesis_cost
        for r,b,blocks in zip(rows,buf,refs):
            r.inner = tuple(b.inner)
            r._cooldown = b.cooldown
            if b.won:
                for k,v in zip(VECTORS,blocks):
                    setattr(r,k,v)

    def dump_internal(self):
        c = self.sparse
        return dict(version=58,base=super().dump_internal(),rng=c.rng,stride=c.stride,
                    hold=c.hold,cooldown=[getattr(r,"_cooldown",0)
                                          for r in transitions(self.associative)])

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=58:
            super().restore_internal(data)
        else:
            if set(data)!={"version","base","rng","stride","hold","cooldown"}:
                raise ValueError("invalid sparse snapshot")
            super().restore_internal(data["base"])
            self.sparse = control(data["rng"],data["stride"],data["hold"])
            rows = transitions(self.associative)
            counters = data["cooldown"]
            if (type(counters)!=list or len(counters)!=len(rows) or
                    any(type(x)!=int or not 0<=x<=self.sparse.hold for x in counters)):
                raise ValueError("invalid cooldowns")
            for r,x in zip(rows,counters):
                r._cooldown = x
        if self.precision=="int4_sr":
            for r in transitions(self.associative):
                for k in VECTORS:
                    if v:=getattr(r,k):
                        setattr(r,k,self.block_type(v.data))


class Chunks58:
    """Independent competitive bank with contiguous, writable V54 blocks."""
    def __init__(self,seed=57,count=8,hold=2,simd="auto"):
        from .dialogue55 import select
        from .chunks57 import Chunks
        self.isa = select(simd)
        self.control = control(Random(seed+1).getrandbits(64) or 1,1,hold)
        init = Chunks(seed,count)
        self.weights = C.create_string_buffer(b"".join(w.data for w in init.weights),count*20)
        self.cooldown = (C.c_int*count)()

    def _compete(self,*args):
        return native58().mara_compete58(*args)

    def respond(self,vector,learn=False):
        from .chunks57 import unit
        x = (C.c_double*32)(*unit(vector))
        i,score = C.c_int(),C.c_double()
        check(self._compete(self.isa,len(self.cooldown),self.weights,self.cooldown,
                                       x,int(learn),C.byref(self.control),C.byref(i),C.byref(score)))
        return (i.value if i.value>=0 else None),score.value

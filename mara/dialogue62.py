"""V62. A speaker-local recurrent layer with signed, plastic INT4 synapses."""
import ctypes as C
from functools import lru_cache

from .dialogue60 import COUNT, check
from .dialogue61 import Chunks61, Core61, native61


class Links(C.Structure):
    _fields_ = [("rng", C.c_uint64), ("edges", C.c_uint8*32),
                ("trace", C.c_float*COUNT), ("activity", C.c_float*COUNT)]

    def state(self):
        return dict(rng=self.rng, edges=bytes(self.edges).hex(),
                    trace=list(self.trace), activity=list(self.activity))

    def restore(self, data):
        if (type(data)!=dict or data.keys()!=self.state().keys() or
                type(data["rng"])!=int or not 0<data["rng"]<2**64 or
                type(data["edges"])!=str or len(data["edges"])!=64):
            raise ValueError("invalid synapse payload")
        raw = bytes.fromhex(data["edges"])
        if len(raw)!=32 or "8" in data["edges"]:
            raise ValueError("invalid signed nibble")
        self.edges[:] = raw
        if any(row[i] for i,row in enumerate(self.matrix())):
            raise ValueError("self connections are forbidden")
        self.rng = data["rng"]
        for name,lo in (("trace",0),("activity",-1)):
            v = data[name]
            if (type(v)!=list or len(v)!=COUNT or
                    any(type(x) not in (int,float) or not lo<=x<=1 for x in v)):
                raise ValueError("invalid "+name)
            getattr(self,name)[:] = v

    def matrix(self):
        q = [(b>>shift)&15 for b in self.edges for shift in (0,4)]
        w = [x if x<8 else x-16 for x in q]
        return [w[i:i+COUNT] for i in range(0,len(w),COUNT)]


@lru_cache
def native62():
    lib = native61()
    ptr = C.POINTER(Links)
    lib.mara_links62_observe.argtypes = [ptr,C.c_int,C.c_float]
    lib.mara_links62_idle.argtypes = [ptr,C.c_int]
    lib.mara_links62_probe.argtypes = [ptr,C.c_int,C.c_int,C.POINTER(C.c_float)]
    return lib


class Chunks62(Chunks61):
    def __init__(self,seed=57,**kw):
        super().__init__(seed,count=COUNT,**kw)
        self.links = Links(rng=(self.control.rng ^ 0x620062) or 1)
        self.energy = 1.

    def respond(self,vector,learn=False,*,isolated=False):
        surprise = self.history.surprise
        winner,score = super().respond(vector,learn,isolated=isolated)
        if learn and winner is not None:
            self.observe(winner,self.energy*(.5+.5*surprise))
        return winner,score

    def observe(self,winner,modulation=1.):
        if type(winner)!=int or not 0<=winner<COUNT or not 0<=modulation<=1:
            raise ValueError("invalid winner or modulation")
        check(native62().mara_links62_observe(self.links,winner,modulation))

    def probe(self,cue,hops=1):
        if type(cue)!=int or not 0<=cue<COUNT or type(hops)!=int or not 1<=hops<=128:
            raise ValueError("invalid probe")
        out = (C.c_float*COUNT)()
        check(native62().mara_links62_probe(self.links,cue,hops,out))
        return tuple(out)

    def reset(self):
        super().reset()
        self.links.trace[:] = self.links.activity[:] = [0.]*COUNT

    def decay(self,ticks):
        if type(ticks)!=int or not 0<=ticks<2**31:
            raise ValueError("invalid elapsed ticks")
        super().decay(ticks)
        check(native62().mara_links62_idle(self.links,ticks))


class LinkedField(Core61.event_type):
    def modulate(self,pending,contest):
        result = super().modulate(pending,contest)
        bank = self.core60.banks.get(self.sid)
        if bank and self.cue and contest.activations:
            cue,_ = bank.respond(self.encode(self.cue),isolated=True)
            drive = bank.probe(cue)
            for answer in contest.activations:
                dest,_ = bank.respond(self.encode(answer),isolated=True)
                signal = .7*drive[dest]+.3*bank.links.activity[dest]
                contest.activations[answer] *= 1+.5*signal
        return result


class Core62(Core61):
    event_type = LinkedField

    def _make_bank(self):
        return Chunks62(self.field.seed,simd=self.simd,regime=self.regime)

    def bank(self,sid):
        bank = super().bank(sid)
        if bank:
            bank.energy = self.energy
        return bank

    def dump_internal(self):
        return dict(version=62,base=super().dump_internal(),
                    links={sid:b.links.state() for sid,b in self.banks.items()})

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=62:
            return super().restore_internal(data)
        if (set(data)!={"version","base","links"} or type(data["base"])!=dict or
                data["base"].get("version")!=61 or type(data["links"])!=dict):
            raise ValueError("invalid V62 snapshot")
        super().restore_internal(data["base"])
        if data["links"].keys()!=self.banks.keys():
            raise ValueError("synapse owners do not match")
        for sid,b in self.banks.items():
            b.links.restore(data["links"][sid])

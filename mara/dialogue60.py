"""V60. Speaker-local context before V59 competition, delayed credit afterwards."""
import ctypes as C
from functools import lru_cache
from struct import unpack_from

from .chunks57 import unit
from .dialogue59 import Chunks59, Core59, native59, check
from .dialogue48 import STEP

MODES = ("A","B","C","D")
COUNT = 8
SLOTS = COUNT+1


class History(C.Structure):
    _fields_ = [("context",C.c_int16*16),("eligible",C.c_int16*16),
                ("familiarity",C.c_float),("surprise",C.c_float)]


@lru_cache
def native60():
    lib = native59()
    lib.mara_context60.argtypes = [*lib.mara_compete59.argtypes,C.POINTER(History),
                                   C.c_int,C.c_int,C.c_float,C.POINTER(C.c_float)]
    lib.mara_decay60.argtypes = [C.POINTER(History),C.c_int,C.c_int]
    return lib


class Chunks60(Chunks59):
    def __init__(self,*args,variant="D",shift=2,beta=None,**kw):
        super().__init__(*args,**kw)
        self.variant = MODES.index(variant)
        if beta is None:
            beta = .55 if self.variant<2 else .65
        if (type(shift)!=int or shift not in (2,3) or type(beta) not in (int,float)
                or not .4<=beta<=.65):
            raise ValueError("invalid trace settings")
        self.shift,self.beta = shift,beta
        self.history = History()

    def respond(self,vector,learn=False,*,isolated=False):
        if isolated and learn:
            raise ValueError("isolated probes are read-only")
        x = (C.c_double*32)(*unit(vector))
        i,score,b = C.c_int(),C.c_double(),C.c_float()
        history = History() if isolated else self.history
        cooldown = type(self.cooldown)() if isolated else self.cooldown
        ctrl = self.control if learn else type(self.control).from_buffer_copy(self.control)
        check(self._step(isolated,self.isa,len(cooldown),self.weights,cooldown,x,
              int(learn),C.byref(ctrl),C.byref(i),C.byref(score),C.byref(history),
              self.variant,self.shift,self.beta,C.byref(b)))
        return (i.value if i.value>=0 else None),score.value

    def _step(self,isolated,*args):
        return native60().mara_context60(*args)

    def decay(self,ticks):
        if type(ticks)!=int or ticks<0:
            raise ValueError("invalid elapsed ticks")
        check(native60().mara_decay60(C.byref(self.history),self.shift,min(128,ticks)))
        for j,v in enumerate(self.cooldown):
            self.cooldown[j] = max(0,v-ticks)

    def reset(self):
        self.history = History()
        self.cooldown[:] = [0]*len(self.cooldown)

    def state(self):
        return dict(weights=self.weights.raw.hex(),rng=self.control.rng,cooldown=list(self.cooldown),
                    context=list(self.history.context),eligible=list(self.history.eligible),
                    familiarity=self.history.familiarity,surprise=self.history.surprise)

    def restore(self,data):
        if type(data)!=dict or data.keys()!=self.state().keys():
            raise ValueError("bad bank schema")
        def check_list(k,n,lo,hi):
            v=data[k]
            if type(v)!=list or len(v)!=n or any(type(x)!=int or not lo<=x<=hi for x in v):
                raise ValueError("bad "+k)
            return v
        if (type(data["weights"])!=str or len(data["weights"])!=C.sizeof(self.weights)*2
                or type(data["rng"])!=int or not 0<data["rng"]<2**64):
            raise ValueError("bad bank payload")
        raw = bytes.fromhex(data["weights"])
        if len(raw)!=C.sizeof(self.weights) or any(not 0<=unpack_from("<f",raw,i)[0]<=1
                                                  for i in range(0,len(raw),20)):
            raise ValueError("bad bank weights")
        self.weights.raw = raw
        self.control.rng = data["rng"]
        self.cooldown[:] = check_list("cooldown",len(self.cooldown),0,self.control.hold)
        for k in ("context","eligible"):
            getattr(self.history,k)[:] = check_list(k,16,-16384,16384)
        for k in ("familiarity","surprise"):
            if type(data[k]) not in (float,int) or not 0<=data[k]<=1:
                raise ValueError("bad "+k)
            setattr(self.history,k,data[k])


class ContextField(Core59.event_type):
    def __init__(self,core,sid,text):
        super().__init__(core,sid,text)
        self.core60 = core

    def activate(self,contest):
        super().activate(contest)
        bank = self.core60.banks.get(self.sid)
        if not bank or not self.cue:
            return
        # Only boost already supported continuations from this speaker.
        current,score = bank.respond(self.encode(self.cue))
        if current is None:
            return
        boost = {}
        for row in self.rows:
            if row.value in contest.activations:
                other,strength = bank.respond(self.encode(row.cue),isolated=True)
                support = (current==other)*max(0.,score)*max(0.,strength)*row.strength
                boost[row.value] = max(boost.get(row.value,0.),support)
        for word,mass in boost.items():
            contest.activations[word] *= 1+mass

    def record(self,layer,history,output,error,familiarity):
        super().record(layer,history,output,error,familiarity)
        if not self.cue or self.core60.field.plastic_frozen:
            return
        bank = self.core60.bank(self.sid)
        if bank:
            for token in self.cue.split():
                bank.respond(self.encode(token),True)


class Core60(Core59):
    event_type = ContextField

    def __init__(self,*args,variant="D",**kwargs):
        if variant not in MODES:
            raise ValueError("invalid variant")
        self.variant,self.banks = variant,{}
        super().__init__(*args,**kwargs)

    def _make_bank(self):
        return Chunks60(self.field.seed,COUNT,variant=self.variant,simd=self.simd)

    def bank(self,sid):
        m = self.memory
        if sid not in m.speakers:
            raise ValueError("unknown speaker")
        if sid not in self.banks:
            if not m.room(SLOTS+1,optional=True):
                return None
            self.banks[sid] = self._make_bank()
            m.context_slots+=SLOTS
            m.check()
        return self.banks[sid]

    def set_simd(self,mode):
        super().set_simd(mode)
        for bank in self.banks.values():
            bank.isa = self.isa

    def advance_ns(self,delta):
        before = self.elapsed_ns//STEP
        super().advance_ns(delta)
        steps = self.elapsed_ns//STEP-before
        if steps and not (self.field.frozen or self.associative.frozen or self.field.plastic_frozen):
            for bank in self.banks.values():
                bank.decay(steps)

    def new_session(self,speaker_id):
        result = super().new_session(speaker_id)
        if speaker_id in self.banks:
            self.banks[speaker_id].reset()
        return result

    def dump_internal(self):
        return dict(version=60,base=super().dump_internal(),variant=self.variant,
                    banks={sid:b.state() for sid,b in self.banks.items()})

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=60:
            return super().restore_internal(data)
        if (set(data)!={"version","base","variant","banks"} or data["variant"] not in MODES
                or type(data["banks"])!=dict or not data["banks"].keys()<=self.memory.speakers.keys()
                or self.memory.used+len(data["banks"])*SLOTS>self.memory.limit):
            raise ValueError("invalid V60 snapshot")
        super().restore_internal(data["base"])
        self.variant=data["variant"]
        for sid,payload in data["banks"].items():
            b=self._make_bank()
            b.restore(payload)
            self.banks[sid]=b
            self.memory.context_slots+=SLOTS
        self.memory.check()

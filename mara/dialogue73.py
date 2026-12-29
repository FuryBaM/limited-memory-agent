"""Bounded online policy search over attention and prototype competition."""
import ctypes as C
from dataclasses import asdict, dataclass, field
from math import tanh
from random import Random

from .dialogue72 import Core72, Chunks72
from .dialogue70 import QUANTUM, SWITCH
from .dialogue64 import stream_seed

MODES = ("fixed", "explore", "adaptive")
RESERVE = 5  # four slow coordinates and one scalar feedback accumulator


@dataclass
class Regulation:
    mode: str = "adaptive"
    weights: list = field(default_factory=lambda: [0.]*4)
    rounds: int = 0
    previous: float = 0.
    total: float = 0.
    count: int = 0
    samples: int = 0

    def validate(self):
        if (self.mode not in MODES or type(self.weights)!=list or len(self.weights)!=4
                or any(type(x) not in (float,int) or not -2<=x<=2 for x in self.weights)
                or any(type(x)!=int or not 0<=x<2**63 for x in (self.rounds,self.count,self.samples))
                or type(self.previous) not in (float,int) or not -3<=self.previous<=1
                or type(self.total) not in (float,int) or not -3*self.count<=self.total<=self.count):
            raise ValueError("invalid V73 regulation")

    def direction(self,seed):
        rng = Random(stream_seed(seed, f"meta/{self.rounds//2}"))
        return [rng.choice((-1,1)) for _ in self.weights]

    def controls(self,seed):
        step = .42*(1-2*(self.rounds%2))*int(self.mode!="fixed")
        return tuple(.5+.5*tanh(w+step*d) for w,d in zip(self.weights,self.direction(seed)))

    def credit(self,seed,value,close):
        self.total += value
        self.count += 1
        if not close:
            return
        score = self.total/self.count
        if self.rounds%2 and self.mode=="adaptive":
            # Antithetic perturbations, one observed batch per sign.
            gradient = (self.previous-score)/.84
            self.weights = [max(-2.,min(2.,w+.65*d*gradient))
                            for w,d in zip(self.weights,self.direction(seed))]
        self.previous = score
        self.rounds += 1
        self.total = 0.
        self.count = 0


class Chunks73(Chunks72):
    def _rank_drive(self,noise):
        rng = Random(stream_seed(self.meta_seed,f"rank/{self.regulator.samples}"))
        return (C.c_float*8)(*(rng.uniform(-.14,.14)*noise for _ in range(8)))

    def respond(self,vector,learn=False,*,isolated=False):
        if not learn or isolated or self.regime not in ("off","fatigue"):
            return super().respond(vector,learn,isolated=isolated)
        policy = self.regulator
        _,_,noise,inhibition = policy.controls(self.meta_seed)
        # Independent of the stochastic rounding stream. Read-only probes never draw.
        generated = self.drive is None
        if generated:
            self.drive = self._rank_drive(noise)
        try:
            winner,score = super().respond(vector,learn=True)
        finally:
            if generated:
                self.drive = None
        policy.samples += int(generated)
        if self.regime=="fatigue" and winner is not None:
            # V61 already decayed all traces and deposited .25 on the winner.
            state = self.excitation[winner]
            state.fatigue = max(0.,state.fatigue-.25*(1-inhibition))
        return winner,score


class Core73(Core72):
    bank_type = Chunks73

    def __init__(self,*args,regulation="adaptive",**kw):
        self.regulator = Regulation(mode=regulation)
        self.regulator.validate()
        super().__init__(*args,**kw)
        if not self.memory.room(RESERVE,optional=True):
            raise ValueError("insufficient regulation budget")
        self.memory.context_slots += RESERVE
        self.memory.check()

    def _make_bank(self):
        b = self.bank_type(self.field.seed,simd=self.simd,regime=self.regime,
                     mode=self.mode,amplitude=self.amplitude,stochastic=self.stochastic)
        b.regulator,b.meta_seed = self.regulator,self.field.seed
        return b

    def controls(self):
        return self.regulator.controls(self.field.seed)

    def _priority(self,j):
        hold,age,_,_ = self.controls()
        wait = self.ticks-(j.last or j.born)
        return super()._priority(j)*(1+4*hold*(j.number==self.running))*(1+.25*age*wait)

    def signal(self,state,action,horizon,activation):
        empty = all(k in self.cursors for k in self.jobs)
        key = super().signal(state,action,horizon,activation)
        if empty and key is not None:
            # Discard incomplete credit when the last external task was cancelled.
            self.regulator.count = 0
            self.regulator.total = 0.
        return key

    def resolve(self,number,benefit,harm):
        # Read the source forecast before V70 incorporates the external outcome.
        j = self.jobs.get(number) if type(number)==int else None
        if j is None:
            raise ValueError("unknown job")
        source = self.sources[j.state]
        good,bad = source.good,source.bad
        result = super().resolve(number,benefit,harm)
        if not self.locked and self.attention=="plastic":
            error = (abs(benefit-good)+abs(harm-bad))/2
            expense = j.cost/(j.horizon*(QUANTUM+SWITCH))
            score = benefit-1.25*harm-.3*error-.4*expense
            self.regulator.credit(self.field.seed,score,all(k in self.cursors for k in self.jobs))
        return result

    def dump_internal(self):
        return dict(version=73,base=super().dump_internal(),policy=asdict(self.regulator))

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==73:
            if (set(data)!={"version","base","policy"} or type(data["base"])!=dict
                    or data["base"].get("version")!=72 or type(data["policy"])!=dict
                    or data["policy"].keys()!=asdict(Regulation()).keys()):
                raise ValueError("invalid V73 snapshot")
            self.regulator = Regulation(**data["policy"])
            self.regulator.validate()
            self.regulator.weights = list(self.regulator.weights)
            data = data["base"]
        super().restore_internal(data)

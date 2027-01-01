"""Reversible competition between consolidated support and repeated outcomes."""
from math import exp
from .curiosity91 import N,K
from .replay92 import Replay

MODES = ("v92","inhibit","redirect","slow")


class AdaptiveReplay(Replay):
    def __init__(self,*args,mode="redirect",**kwargs):
        if mode not in MODES:
            raise ValueError("invalid V93 mode")
        super().__init__(*args,**kwargs)
        self.mode = mode
        self.last_seen = [None]*N
        self.confirmed = [[0.]*K for _ in range(N)]

    def observe(self,x,y):
        event = super().observe(x,y)
        # Only an external observation advances this row's evidence clock.
        trace = self.confirmed[x]
        decay = .6 if self.mode=="slow" else .25
        trace[:] = [decay*v for v in trace]
        trace[y] += (1-decay)*(self.last_seen[x]==y)
        self.last_seen[x] = y
        return event

    def archive(self,x):
        return super().read(x)

    def read(self,x):
        raw = self.archive(x)
        if self.mode=="v92":
            return raw
        evidence = self.confirmed[x]
        exponent,scale = (4,6.) if self.mode=="slow" else (2,2.4)
        votes = [v**exponent for v in evidence]
        strength = sum(votes)
        # At zero evidence, or in an empty bank, the projection is unchanged.
        gain = 1-exp(-scale*strength)
        mass = sum(raw)
        fraction = gain/max(1e-15,strength)
        if self.mode=="inhibit":
            return [(1-gain+fraction*v)*w for w,v in zip(raw,votes)]
        return [(1-gain)*w+fraction*v*mass for w,v in zip(raw,votes)]

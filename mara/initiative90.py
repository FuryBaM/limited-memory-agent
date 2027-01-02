"""Offline audience competition over shared, public motor proposals."""
from math import exp, isfinite
from random import Random

from .contracts import identity
from .dialogue48 import Rhythm
from .dialogue81 import UNIT
from .dialogue89 import Reserve
from .homeostasis import clip


def contact_weight(expected,cost,energy,depth):
    return exp((expected-.5-cost/energy-depth)/.20)


class Initiative:
    """Only numeric activity, opaque identities and post-action outcomes enter here."""
    def __init__(self, speakers, seed, plastic=True):
        speakers = tuple(speakers)
        for sid in speakers:
            identity(sid)
        if not 1 <= len(speakers) <= 4 or len(set(speakers)) != len(speakers):
            raise ValueError("expected one to four distinct speakers")
        self.weights = dict.fromkeys(speakers, (.5,.5))
        self.random = Random(seed)
        self.rhythm = Rhythm()
        self.reserve = Reserve()
        self.energy = 1.
        self.plastic = plastic
        self.pending = None
        self.serial = 0

    def advance(self, ticks=20):
        for _ in range(ticks):
            self.energy = self.rhythm.step(self.energy)
            self.reserve.recover(.1,self.energy)

    def probabilities(self, support, symbols):
        if not 0<=support<=1 or type(symbols)!=int or symbols<0:
            raise ValueError("invalid motor activity")
        cost = UNIT*symbols
        scores = {None:1.}
        if 0<cost<=self.energy:
            for sid,(weak,strong) in self.weights.items():
                expected = weak*(1-support)+strong*support
                scores[sid] = contact_weight(expected,cost,self.energy,self.rhythm.sleep_depth)
        total = sum(scores.values())
        return {k:v/total for k,v in scores.items()}

    def choose(self, support, symbols):
        if self.pending is not None:
            raise ValueError("unresolved outcome")
        probs = self.probabilities(support,symbols)
        sid = self.random.choices(list(probs),weights=list(probs.values()))[0]
        if sid is None:
            return None,None
        cost = UNIT*symbols
        self.energy -= cost
        self.rhythm.exert(cost)
        self.serial += 1
        self.pending = (sid,self.serial,support)
        return sid,self.serial

    def settle(self,sid,token,benefit):
        if (not self.pending or type(token)!=int or self.pending[:2]!=(sid,token)
                or type(benefit) not in (float,int) or not 0<=benefit<=1 or not isfinite(benefit)):
            raise ValueError("invalid receipt")
        _,_,support = self.pending
        self.pending = None
        activity = (1-support,support)
        weights = self.weights[sid]
        predicted = sum(w*a for w,a in zip(weights,activity))
        self.rhythm.observe(abs(benefit-predicted),self.energy)
        request = self.rhythm.outcome(benefit,0.,predicted,0.)
        pulse = self.reserve.release(request)
        self.rhythm.dopamine += pulse-request
        if self.plastic:
            self.weights[sid] = tuple(clip(w+.8*a*pulse) for w,a in zip(weights,activity))
        return pulse

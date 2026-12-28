"""Isolated competitive INT4 prototypes. No semantic labels in the update."""
from collections import Counter
from math import comb, hypot, isfinite
from random import Random
from statistics import mean

from .dialogue54 import Sliced


def unit(x):
    x = tuple(x)
    norm = hypot(*x)
    if len(x)!=32 or not isfinite(norm) or norm<1e-12:
        raise ValueError("expected 32 finite nonzero coordinates as a vector")
    return tuple(v/norm for v in x)


class Chunks:
    def __init__(self, seed=57, count=8):
        if type(count) is not int or not 1<=count<=200:
            raise ValueError("invalid chunk count")
        init = Random(seed)
        self.rng = Random(seed+1)
        self.weights = [Sliced.pack("int4_sr", unit(init.gauss(0,1) for _ in range(32)),
                                    self.rng) for _ in range(count)]
        self.load = [0.]*count

    def respond(self, vector, learn=False):
        x = unit(vector)
        similarity = [w.dot32(x) for w in self.weights]
        # Recent use transiently inhibits a unit during competition.
        scores = [s-.45*f for s,f in zip(similarity,self.load)]
        i = max(range(len(scores)), key=scores.__getitem__)
        if learn:
            w = self.weights[i]
            rate = .12+.20*(1-similarity[i])
            update = unit(a+rate*(b-a) for a,b in zip(w,x))
            self.weights[i] = Sliced.pack("int4_sr", update, self.rng)
            self.load = [.95*f+.05*(j==i) for j,f in enumerate(self.load)]
        return i,similarity[i]


def score(model, test):
    # Labels enter only here. Pairwise agreement penalizes collapse to one unit.
    pairs = [(label,model.respond(x)[0]) for label,x in test]
    def same(items):
        return sum(comb(n,2) for n in Counter(items).values())
    shared = same(pairs)
    related = same(i for i,_ in pairs)
    together = same(j for _,j in pairs)
    return dict(same=shared/related, different=(together-shared)/(comb(len(test),2)-related),
                active=len(set(j for _,j in pairs)))


def experiment(seeds=range(10)):
    trials = []
    for seed in seeds:
        rng = Random(1000+seed)
        centers = [unit(rng.gauss(0,1) for _ in range(32)) for _ in range(6)]
        def sample(i):
            return unit(v+rng.gauss(0,.13) for v in centers[i])
        test = [(i,sample(i)) for i in range(6) for _ in range(20)]
        model = Chunks(seed)
        before = score(model,test)
        for _ in range(360):
            model.respond(sample(rng.randrange(6)),learn=True)
        trials.append(dict(seed=seed,before=before,after=score(model,test)))
    return dict(trials=trials, **{k:{m:mean(t[k][m] for t in trials)
                for m in ("same","different","active")} for k in ("before","after")})

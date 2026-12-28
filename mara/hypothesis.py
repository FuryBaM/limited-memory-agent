"""Transport sensory origins along active transitions. No hypothesis feeds replay."""
from collections import defaultdict
from math import exp, hypot
from functools import singledispatch

from .sequence import normalize

ZERO = (0.,)*32


def bounded(v):
    scale = max(1., hypot(*v))
    return tuple(x/scale for x in v)


@singledispatch
def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def step(rows, cues, dt, rate):
    incoming = defaultdict(lambda: [0.]*32)
    for r in rows:
        pool = incoming[r.speaker, normalize(r.value)]
        for i, x in enumerate(r.origin or ZERO):
            pool[i] += x

    burn = 0.
    for r in rows:
        pre = bounded(incoming[r.speaker, r.cue])
        activity = r.inner[1]
        drive = bounded(tuple(.55*x+.85*y for x, y in zip(cues[r.cue], pre)))
        r.origin = tuple(x+(1-exp(-dt/.5))*(activity*y-x)
                         for x, y in zip(r.origin or ZERO, drive))
        old = r.hypothesis or ZERO
        growth = dt*rate*activity*r.strength
        scale = 1+growth*hypot(*pre)+dt/45
        r.hypothesis = bounded(tuple((x+growth*y)/scale
                                     for x, y in zip(old, pre)))
        burn += .025*hypot(*(x-y for x, y in zip(old, r.hypothesis)))
    return burn


def feedback(weights, cue, agreement, rate):
    # Credit is local to the component that predicted this observation.
    mass = max(0., dot(weights, cue))
    delta = rate*mass*(agreement*(1-mass) - (1-agreement))
    return bounded(tuple(x+delta*y for x, y in zip(weights, cue)))

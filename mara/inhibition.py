"""Cue-specific inhibitory plasticity. No labels, timers or discrete modes."""
from math import exp
from .hypothesis import bounded, dot, ZERO


def load(weights, x):
    return 8*max(0., dot(weights, x))


def adapt(weights, x, excitation, agreement, error, trust):
    # A decaying trace keeps a recently suppressed prediction eligible for credit.
    i = load(weights, x)/8
    support = excitation + .3*i
    eligibility = support/(.04+support)
    growth = (1-i)*eligibility*(1-agreement)*(.25+.75*error)
    delta = trust*(growth-.65*i*agreement)
    return bounded(tuple(w+delta*u for w, u in zip(weights or ZERO, x)))


def fade(weights, seconds):
    factor = exp(-seconds/120)
    return tuple(v*factor for v in weights)

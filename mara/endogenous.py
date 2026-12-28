"""Synchronous continuous field over learned transitions. No observation writes."""
from collections import defaultdict
from math import exp, tanh

from .sequence import normalize


def integrate(rows, dt, energy, state, spread, plasticity, noise, replay_gain):
    """Each unit represents a transition. Incoming activity is pooled by cue.
    inner = (external impulse, activity, adaptation, reversible facilitation).
    """
    incoming = defaultdict(float)
    competing = defaultdict(float)
    total = defaultdict(float)
    for r in rows:
        activity = r.inner[1]
        incoming[r.speaker, normalize(r.value)] += activity
        competing[r.speaker, r.cue] += activity
        total[r.speaker] += activity

    gain = energy*(.85 + .15*state.attention + .2*state.sleep_depth)
    eta = plasticity*state.plasticity*(.09 + .23*state.sleep_depth)
    cost = conflict = 0.
    for r, jitter in zip(rows, noise):
        pulse, a, fatigue, facilitation = r.inner
        pre = tanh(incoming[r.speaker, r.cue])
        rivals = competing[r.speaker, r.cue]-a
        conflict += a*rivals
        inhibition = .16*(total[r.speaker]-a) + .7*rivals + 1.4*fatigue
        weight = r.strength*(1+.6*facilitation)
        resonance = spread*2.6*weight*pre
        persistence = (.55+.35*r.strength)*a
        replay = replay_gain*state.sleep_depth*(.16 + .27*weight + .11*r.salience)
        stimulation = 2*pulse + resonance + persistence + .12*r.salience + replay + jitter*(1+state.sleep_depth)
        drive = gain*stimulation - inhibition - .64
        target = .5 + .5*tanh(4*drive)
        next_a = a + (1-exp(-dt/.34))*(target-a)
        adaptation = fatigue + (1-exp(-dt/1.6))*(a-fatigue)
        coactivation = spread*pre*a
        delta = dt*eta*(coactivation*(1-facilitation) - .14*facilitation)
        r.inner = (pulse*exp(-dt/.35), next_a, adaptation, facilitation+delta)
        cost += dt*.012*next_a**2 + .035*abs(delta)
    return cost, conflict

"""Local task streams. Each stream exposes its next observation on its next visit."""
from collections import Counter
from random import Random

from .contracts import DOMAINS, ObservationInput, unit
from .field import EFFORT


class WorldEnv:
    """A shuffled round contains exactly one visit to each independent process."""

    def __init__(self, seed=0, profile=None):
        self._rng = Random(seed)
        profile = {} if profile is None else profile
        adjustable = tuple(d for d in DOMAINS if d != 'noise')
        if not isinstance(profile, dict) or set(profile) - set(adjustable):
            raise ValueError('unknown world profile')
        self._rates = {}
        for domain in adjustable:
            rate = profile.get(domain, self._rng.uniform(.68, .99))
            unit(rate)
            self._rates[domain] = rate
        # A change of policy on one task cannot affect another task's randomness
        # or the order of the subsequent observations.
        self._sources = {d: Random(self._rng.getrandbits(64)) for d in DOMAINS}
        self._queue = []
        self._reading = self._rng.randrange(256)
        self._fault = 1 << self._rng.randrange(8)
        self._sequence = list(range(5, 0, -1))
        self._signal = self._rng.randrange(256)
        self._samples = 0
        self._next()

    def _next(self):
        if not self._queue:
            self._queue = list(DOMAINS)
            self._rng.shuffle(self._queue)
        self.domain = self._queue.pop()

    def observe(self):
        sensors = {
            'anomalies': dict(reading=self._reading, reference=self._reading ^ self._fault),
            'structure': dict(order=''.join(map(str, self._sequence))),
            'novelty': dict(signal=self._signal),
            'noise': dict(signal=0),
        }
        return ObservationInput('world/' + self.domain,
                                features=dict(intent='request', domain=self.domain,
                                              **sensors[self.domain]))

    def step(self, action):
        if action not in EFFORT:
            raise ValueError('unknown world action')
        domain = self.domain
        rng = self._sources[domain]
        if domain == 'anomalies':
            # A detected mismatch can be checked or the faulty reading discarded.
            if (action in ('engage', 'refuse') and self._fault
                    and rng.random() < self._rates[domain]):
                self._reading ^= self._fault
                self._fault = 1 << rng.randrange(8)
        elif domain == 'structure' and action == 'engage':
            if rng.random() < self._rates[domain]:
                seq = self._sequence
                for i in range(len(seq)-1):
                    if seq[i] > seq[i+1]:
                        seq[i], seq[i+1] = seq[i+1], seq[i]
                        break
                else:
                    seq.reverse()
        elif domain == 'novelty' and action == 'engage':
            # Integration of repeated samples improves decoding of the next signal.
            self._samples += 1
            precision = self._samples / (self._samples + 6)
            if rng.random() < self._rates[domain] * precision:
                self._signal = (self._signal + rng.randrange(1, 256)) % 256
        # No action changes the stationary source.
        self._next()
        return self.observe()


def grow(core, steps, seed=0, profile=None):
    if type(steps) is not int or steps < 0:
        raise ValueError('invalid step count')
    world = WorldEnv(seed, profile)
    counts = {domain: Counter() for domain in DOMAINS}
    obs = world.observe()
    for _ in range(steps):
        decision = core.process(obs)
        if 'capacity' in decision.reason_nodes:
            raise ValueError('no memory for world identity')
        action = core.field.last_action or 'silence'
        counts[world.domain][action] += 1
        obs = world.step(action)
    return counts

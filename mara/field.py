"""Bounded, local action values. No dialogue text or speaker table lives here."""
from dataclasses import dataclass
from hashlib import blake2s
import json
from types import MappingProxyType

from .contracts import DOMAINS, SelfReport

EFFORT = MappingProxyType(dict(engage=.16, pushback=.05, brush_off=.05, refuse=.10, silence=0.))
ACTIVE_LIMIT = 800
TOTAL_LIMIT = 1000


def digest(*values):
    payload = json.dumps(values, sort_keys=True, separators=(',', ':')).encode()
    return blake2s(payload, digest_size=16).hexdigest()


def domain_key(domain):
    return digest('domain', domain)


@dataclass(slots=True)
class Parameter:
    weight: float
    heat: float = 0.
    zone: str = 'plastic'
    age: int = 0


@dataclass(frozen=True, slots=True)
class Trace:
    keys: tuple
    action: str
    risk: float
    surprise: float

    @property
    def signature(self):
        return self.keys[0][0]

    @property
    def effort_cost(self):
        return EFFORT[self.action]


class PlasticField:
    def __init__(self, seed=0, frozen=False):
        if type(seed) is not int or not 0 <= seed < 2**63 or type(frozen) is not bool:
            raise ValueError('invalid field configuration')
        self.seed = seed
        self.frozen = frozen
        self.plastic_frozen = False
        self._zones = {'active': {}, 'plastic': {}}
        self.pruned = 0
        self.last_action = self.last_zone = self.prev_delta = None

    @property
    def active(self):
        return MappingProxyType(self._zones['active'])

    @property
    def plastic(self):
        return MappingProxyType(self._zones['plastic'])

    @property
    def plastic_capacity(self):
        return TOTAL_LIMIT - len(self._zones['active'])

    def diagnostics(self):
        return dict(active=len(self.active), plastic=len(self.plastic), pruned=self.pruned,
                    plastic_capacity=self.plastic_capacity, prev_delta=self.prev_delta,
                    action=self.last_action, zone=self.last_zone)

    def tick(self):
        self.last_action = self.last_zone = self.prev_delta = None
        for table in self._zones.values():
            for p in table.values():
                p.age += 1
                p.heat *= .995

    @staticmethod
    def _rank(param):
        return param.heat, -param.age

    def _prune(self, table, challenger):
        victim = min(table, key=lambda k: self._rank(table[k]))
        if table[victim].heat >= challenger.heat:
            return False
        del table[victim]
        self.pruned += 1
        return True

    def _grow(self, keys, initial):
        table = self._zones['plastic']
        missing = [key for key in keys if self._get(key) is None]
        # Make room first so a new detail cannot immediately evict its own base.
        while len(table) + len(missing) > self.plastic_capacity:
            # Free the globally coldest slot. Keep a voted link if its partner is new.
            zone, victim = min(
                ((zone, k) for zone, params in self._zones.items() for k in params if k not in keys),
                key=lambda item: self._rank(self._zones[item[0]][item[1]]))
            del self._zones[zone][victim]
            self.pruned += 1
        for key in missing:
            table[key] = Parameter(initial)

    def _promote(self, key, param):
        active = self._zones['active']
        if len(active) == ACTIVE_LIMIT and not self._prune(active, param):
            return
        del self._zones['plastic'][key]
        param.zone = 'active'
        active[key] = param

    def _get(self, key):
        return self._zones['active'].get(key) or self._zones['plastic'].get(key)

    def choose(self, contexts, default, risk, surprise, domain=None):
        """Blend personal and situation-specific votes. Grow only the winner."""
        votes = {}
        shares = (.75, .25)
        if domain in DOMAINS:
            contexts = (*contexts, domain_key(domain))
            shares = (.15, .05, .80)
        for action, cost in EFFORT.items():
            if default == 'refuse' and action == 'engage':
                continue  # No assent across a protected refusal.
            # Optimistic starting estimates for untried responses. Stable tie breaks.
            initial = .22 if action == default else (.04 - .2*cost if cost else 0.)
            parts = []
            shared = self._get((contexts[-1], action)) if len(contexts) == 3 else None
            if shared:
                initial = shared.weight
            for context, share in zip(contexts, shares):
                key = (context, action)
                param = self._get(key)
                zone = param.zone if param else 'plastic'
                weight = param.weight if param else initial
                # Old, cold estimates become uncertain. Bounded optimism allows
                # revisiting a previously unproductive action after a regime change.
                if param and param is not shared:
                    weight += .22 * param.age / (param.age + 24) / (1 + param.heat)
                vote = share * weight * (1. if zone == 'active' else .7)
                parts.append((vote, key, zone))
            votes[action] = sum(v for v, _, _ in parts), initial, parts

        action = max(votes, key=lambda a: (votes[a][0], digest(self.seed, contexts, a)))
        _, initial, parts = votes[action]
        self.last_action = action
        self.last_zone = max(parts, key=lambda part: abs(part[0]))[2]
        keys = tuple(key for _, key, _ in parts)
        if not self.frozen and not self.plastic_frozen:
            self._grow(keys, initial)
        return Trace(keys, action, risk, surprise)

    def settle(self, trace, risk, surprise, benefit=None, *, signature=None, safe=False):
        """Credit the previous choice once, using an outcome or a dialogue transition."""
        delta = trace.risk - risk
        if benefit is not None:
            delta += benefit - risk + .25*(trace.surprise - surprise)
            rate = .55
        else:
            # Absence of change is weak evidence. A new supported, safe
            # situation or a marked change in risk is more informative.
            if safe and trace.risk < .15 and signature != trace.signature:
                delta += .5
            rate = .4 if abs(delta) >= .15 else .032
        net = self.prev_delta = delta - trace.effort_cost
        if self.frozen:
            return
        for key in trace.keys:
            p = self._get(key)
            if p is None or (self.plastic_frozen and p.zone == 'plastic'):
                continue
            p.age = 0
            p.weight += rate * (net - p.weight)
            if net > 0:
                p.heat = min(12., p.heat + min(net, 1.))
            else:
                p.heat *= .5
            if p.zone == 'plastic' and p.heat >= 2.5:
                self._promote(key, p)

    def transition_error(self, trace, signature):
        """Estimate mismatch between expected and observed structural movement."""
        if len(trace.keys) != 3:
            return None
        shared = self._get(trace.keys[-1])
        if shared is None:
            return None
        # A safe change pays 0.5 before effort in settle().
        expected = min(1., max(0., (shared.weight + trace.effort_cost) / .5))
        return abs(expected - float(signature != trace.signature))

    def report(self):
        """Only shared domain coordinates are attributable across identities."""
        def strength(key, actions):
            return sum(p.heat * max(0., p.weight) for action in actions
                       if (p := self.active.get((key, action))) is not None)

        scores, rejected = [], []
        for domain in DOMAINS:
            key = domain_key(domain)
            work = strength(key, ('engage', 'refuse'))
            skip = strength(key, ('brush_off', 'silence'))
            engage = self._get((key, 'engage'))
            if work or skip or engage:
                scores.append((domain, work, skip))
            if skip > work or (not work and engage and engage.weight < 0):
                rejected.append(domain)
        best = max((work for _, work, skip in scores if work > skip), default=0.)
        dominant = tuple(d for d, work, skip in scores if work == best and work > skip)
        return SelfReport(dominant, tuple(rejected), len(self.active), len(self.plastic),
                          self.pruned, tuple(scores))

"""Bounded, local action values. No dialogue text or speaker table lives here."""
from dataclasses import dataclass
from hashlib import blake2s
import json
from types import MappingProxyType

EFFORT = MappingProxyType(dict(engage=.16, pushback=.05, brush_off=.05, refuse=.10, silence=0.))
LIMITS = MappingProxyType(dict(active=800, plastic=200))


def digest(*values):
    payload = json.dumps(values, sort_keys=True, separators=(',', ':')).encode()
    return blake2s(payload, digest_size=16).hexdigest()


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


class PlasticField:
    def __init__(self, seed=0, frozen=False):
        if type(seed) is not int or not 0 <= seed < 2**63 or type(frozen) is not bool:
            raise ValueError('invalid field configuration')
        self.seed = seed
        self.frozen = frozen
        self.plastic_frozen = False
        self._zones = {zone: {} for zone in LIMITS}
        self.pruned = 0
        self.last_action = self.last_zone = None

    @property
    def active(self):
        return MappingProxyType(self._zones['active'])

    @property
    def plastic(self):
        return MappingProxyType(self._zones['plastic'])

    def diagnostics(self):
        return dict(active=len(self.active), plastic=len(self.plastic), pruned=self.pruned,
                    action=self.last_action, zone=self.last_zone)

    def tick(self):
        self.last_action = self.last_zone = None
        for table in self._zones.values():
            for p in table.values():
                p.age += 1
                p.heat *= .995

    def _prune(self, table, challenger=None):
        victim = min(table, key=lambda k: (table[k].heat, -table[k].age))
        if challenger is not None and table[victim].heat >= challenger.heat:
            return False
        del table[victim]
        self.pruned += 1
        return True

    def _grow(self, keys, initial):
        table = self._zones['plastic']
        missing = [key for key in keys if self._get(key) is None]
        # Make room first so a new detail cannot immediately evict its own base.
        while len(table) + len(missing) > LIMITS['plastic']:
            self._prune(table)
        for key in missing:
            table[key] = Parameter(initial)

    def _promote(self, key, param):
        active = self._zones['active']
        if len(active) == LIMITS['active'] and not self._prune(active, param):
            return
        del self._zones['plastic'][key]
        param.zone = 'active'
        active[key] = param

    def _get(self, key):
        return self._zones['active'].get(key) or self._zones['plastic'].get(key)

    def choose(self, contexts, default, risk, surprise):
        """Blend personal and situation-specific votes. Grow only the winner."""
        votes = {}
        for action, cost in EFFORT.items():
            if default == 'refuse' and action == 'engage':
                continue  # No assent across a protected refusal.
            # Optimistic starting estimates for untried responses. Stable tie breaks.
            initial = .22 if action == default else (.04 - .2*cost if cost else 0.)
            parts = []
            for context, share in zip(contexts, (.75, .25)):
                key = (context, action)
                param = self._get(key)
                zone = param.zone if param else 'plastic'
                weight = param.weight if param else initial
                # Old, cold estimates become uncertain. Bounded optimism allows
                # revisiting a previously unproductive action after a regime change.
                if param:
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

    def settle(self, trace, risk, surprise, benefit=None):
        """Exactly one credit assignment, explicit outcome or next observation."""
        if self.frozen:
            return
        delta = trace.risk - risk + .25*(trace.surprise - surprise)
        if benefit is not None:
            delta += benefit - risk
        net = delta - EFFORT[trace.action]
        rate = .55 if benefit is not None else .032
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

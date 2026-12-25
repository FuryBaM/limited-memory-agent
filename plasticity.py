"""One bounded pool of competing predictions. No environment or phase inputs."""
from dataclasses import dataclass
from math import log1p
from operator import attrgetter

MODES = ('fixed', 'global', 'local', 'single')


@dataclass(slots=True, eq=False)
class Cell:
    state: object
    action: int
    value: float
    surprise: float = 0.5
    confidence: float = 0.
    impact: float = 0.
    heat: float = 1.
    priority: float = 0.
    last: int = 0


class Pool:
    def __init__(self, mode='local', capacity=200):
        if mode not in MODES or type(capacity) is not int or not 1 <= capacity <= 200:
            raise ValueError('invalid pool')
        self.mode, self.capacity = mode, capacity
        self.groups = {}
        self.slots = []
        self.clock = self.evictions = self.forks = self.peak = 0
        self.error = 0.5

    def rate(self, c):
        if self.mode == 'fixed':
            return 0.2
        error = c.surprise if self.mode in ('local', 'single') else self.error
        return min(.85, .025 + .35*(1-c.confidence) + .65*error)

    @property
    def explore(self):
        return .05 + .30*min(1., self.error)

    def winner(self, key):
        group = self.groups.get(key)
        if not group:
            return None
        if len(group) == 1:
            return group[0]
        # Always retain a vote, even when all candidates have large errors.
        return min(group, key=lambda c: c.surprise - .12*c.confidence)

    def predict(self, key):
        c = self.winner(key)
        return c.value if c else 0.

    def refresh(self, c, credit):
        # Local cooling on access and common linear ageing between accesses.
        age = self.clock - c.last
        c.heat = min(30., credit + c.heat * (.998 ** age) * (1-.35*c.surprise))
        c.last = self.clock
        self.rank(c)

    def rank(self, c):
        c.priority = (self.clock/500 + log1p(c.heat) + 2*c.impact
                      + c.confidence - .5*c.surprise)

    def _insert(self, key, reward, parent=None):
        if len(self.slots) == self.capacity:
            victim = min(self.slots, key=attrgetter('priority'))
            if victim is parent:
                victim = min((c for c in self.slots if c is not parent),
                             key=attrgetter('priority'))
            old = (victim.state, victim.action)
            self.groups[old].remove(victim)
            if not self.groups[old]:
                del self.groups[old]
            self.slots.remove(victim)
            self.evictions += 1
        c = Cell(*key, reward, last=self.clock)
        self.groups.setdefault(key, []).append(c)
        self.slots.append(c)
        self.peak = max(self.peak, len(self.slots))
        self.refresh(c, 1.)

    def observe(self, key, reward, baseline=0.):
        if not -1 <= reward <= 1:
            raise ValueError('reward outside [-1, 1]')
        self.clock += 1
        chosen = self.winner(key)
        if chosen is None:
            self._insert(key, reward)
            return
        delta = abs(reward - chosen.value)
        self.error += .04*(delta/2-self.error)
        group = self.groups[key]
        branch = (self.mode != 'single' and len(group)==1 and self.capacity>1 and chosen.confidence>.65
                  and delta>1.4)
        # Score all pre-update predictions, including dormant competitors.
        for c in group:
            err = abs(reward-c.value)/2
            c.surprise += .42*(err-c.surprise)
            if err < .20:
                c.confidence += .18*(1-c.confidence)
            else:
                c.confidence *= 1-.25*err
            self.refresh(c, float(c is chosen))
        if branch:
            self.forks += 1
            self._insert(key, reward, chosen)
            return
        active = self.winner(key)
        active.value += self.rate(active)*(reward-active.value)
        # A reliable negative prediction also changes an action decision.
        active.impact = abs(active.value-baseline)*active.confidence
        self.rank(active)

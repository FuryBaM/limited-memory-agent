"""Bounded episodic predictions. All keys are (sensor axis, value, intervention)."""
from dataclasses import dataclass, replace
from math import isfinite


@dataclass(frozen=True, slots=True)
class Event:
    before: tuple
    motor: tuple
    after: tuple
    benefit: float
    harm: float

    def __post_init__(self):
        if not self.before or len(self.before) != len(self.after):
            raise ValueError('inconsistent sensors')
        if not all(isfinite(x) and 0 <= x <= 1 for x in (self.benefit,self.harm)):
            raise ValueError('invalid outcome')


@dataclass(slots=True)
class Cell:
    outcome: int
    benefit: float
    harm: float
    n: int = 1
    surprise: float = 0.
    heat: float = 1.
    last: int = 0

    @property
    def rate(self):
        return min(.95, .12 + .65*self.surprise + .5/(self.n+1))

    def score(self, y, b, h):
        err = max(float(self.outcome!=y), abs(self.benefit-b), abs(self.harm-h))
        self.surprise += .45*(err-self.surprise)
        self.n += 1
        return err

    def learn(self, y, b, h, err):
        # A new categorical prediction can change before the old one is trusted again.
        alpha = self.rate
        if err and (self.surprise>.44 or self.n<=2):
            self.outcome = y
        self.benefit += alpha*(b-self.benefit)
        self.harm += alpha*(h-self.harm)

    def rank(self, now):
        impact = max(self.benefit,self.harm)*self.n/(self.n+3)
        return (self.heat+2*impact+min(self.n/10,1))/(1+(now-self.last)/120)


class Dual:
    toxic = .60

    def __init__(self, limit=200, min_archive=8):
        if not (type(limit) is int and type(min_archive) is int and 0<=min_archive<limit<=200):
            raise ValueError('invalid budget')
        self.limit, self.min_archive = limit,min_archive
        self.fast, self.archive = {},{}
        self.clock = self.peak = self.evictions = 0
        self.reserve = 0
        self.locked = False

    @property
    def used(self):
        return len(self.fast)+len(self.archive)

    def check(self):
        if self.used>self.limit:
            raise RuntimeError('memory overflow')
        self.peak = max(self.peak,self.used)

    def put(self, layer, key, cell):
        if layer is self.archive and self.locked:
            return False
        if key not in layer and self.used>=self.limit-self.reserve:
            # Archive expands only on consolidation. A foreign context may
            # reclaim its coldest slots down to the protected floor.
            candidates = [self.fast]
            if not self.locked and len(self.archive)>self.min_archive:
                candidates.append(self.archive)
            choices = ((d,k) for d in candidates for k in d
                       if not (d is self.fast and k==key and layer is self.archive))
            pair = min(choices,key=lambda p:p[0][p[1]].rank(self.clock),default=None)
            if pair is None:
                return False
            del pair[0][pair[1]]
            self.evictions += 1
        layer[key] = cell
        self.check()
        return True

    def select(self, key):
        f,a = self.fast.get(key),self.archive.get(key)
        def blocked(c):
            return c is not None and c.n>=3 and c.surprise>self.toxic
        if blocked(f) and blocked(a):
            return min((f,a),key=lambda c:c.surprise),'limited'
        options = [(c,name) for c,name in ((a,'archive'),(f,'fast'))
                   if c is not None and not blocked(c)]
        return min(options,key=lambda p:(p[0].surprise+.08/p[0].n,-p[0].harm),default=(None,'missing'))

    def foreign(self, axis):
        # Do not consolidate novel transitions under a failing sensor model.
        errors = [c.surprise for k,c in self.archive.items() if k[0]==axis]
        return any(err>.40 for err in errors)

    def observe(self, event):
        self.clock += 1
        b,h = event.benefit,event.harm
        for axis,(x,y) in enumerate(zip(event.before,event.after)):
            key = (axis,x,event.motor)
            f,a = self.fast.get(key),self.archive.get(key)
            # All predictions are scored before learning. During quarantine
            # only the archive's monitoring statistics can change.
            if a:
                a.score(y,b,h)
            if f:
                err = f.score(y,b,h)
                f.learn(y,b,h,err)
            elif not self.locked:
                f = Cell(y,b,h,last=self.clock)
                self.put(self.fast,key,f)
            if self.locked:
                continue
            for c in (a,f):
                if c is not None:
                    c.heat = min(12,c.heat*.98**(self.clock-c.last)*(1-.6*c.surprise)+1)
                    c.last = self.clock
            if (not a and f and f.n>=6 and f.surprise<.08
                    and self.fast.get(key) is f and not self.foreign(axis)):
                self.put(self.archive,key,replace(f))

    def quarantine(self):
        self.locked = True
        self.fast.clear()

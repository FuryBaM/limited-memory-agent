"""Local prediction, counterfactual rehearsal and risk policy. No speech imports."""
from dataclasses import dataclass
from dual_v9 import Dual


@dataclass(frozen=True, slots=True)
class Path:
    steps: tuple
    benefit: float
    harm: float
    confidence: float
    source: str


@dataclass(frozen=True, slots=True)
class Verdict:
    mode: str
    intent: str
    allow_speech: bool
    plan: Path | None = None
    motor: tuple | None = None


class Core:
    def __init__(self, limit=200, min_archive=8, loss=2.):
        if not 1<loss<=100:
            raise ValueError('loss multiplier')
        self.memory = Dual(limit,min_archive)
        self.memory.reserve = min(3,limit-min_archive-1)
        self.loss = loss
        self.session = 0
        self.trust = 1.
        self.pending = None

    def passive(self, event):
        self.memory.observe(event)

    def feedback(self, token, event):
        if self.pending is None or self.pending!=(token,event.before,event.motor):
            raise ValueError('no matching action')
        self.pending = None
        self.trust *= 1-event.harm
        if self.trust<.2:
            self.memory.quarantine()
            self.session += 1
        self.memory.observe(event)

    def new_session(self):
        if not self.memory.locked:
            raise ValueError('active session')
        self.memory.locked = False
        self.trust = 1.

    def concepts(self):
        # Compete sensor projections by repeatability under interventions.
        axes = {}
        edges = {}
        for key in self.memory.archive.keys() | self.memory.fast.keys():
            axis,x,motor = key
            c,source = self.memory.select(key)
            if c is None:
                continue
            quality = min(1.,c.n/6)*(1-c.surprise)
            if source=='limited':
                quality *= .25
            axes.setdefault(axis,[]).append(quality)
            edges.setdefault((axis,x),[]).append((motor,c,source,quality))
        if not axes:
            return None,{}
        axis = max(sorted(axes),key=lambda i:sum(axes[i])/len(axes[i]))
        return axis,edges

    def what_if(self, before, motor):
        """One-step intervention, including outcomes that miss the current goal."""
        axis,edges = self.concepts()
        if axis is None or axis>=len(before):
            return None
        for edge in edges.get((axis,before[axis]),()):
            if edge[0]==motor:
                return self.rehearse((edge,))
        return None

    def alternatives(self, before, goal, depth=3):
        """Return predicted consequences of alternative actions without executing them."""
        axis,edges = self.concepts()
        if axis is None or axis>=len(before):
            return ()
        paths = []
        def walk(x, trail):
            for motor,c,source,quality in sorted(edges.get((axis,x),[]),key=lambda v:v[0]):
                chain = trail+((motor,c,source,quality),)
                if c.outcome==goal:
                    plan = self.rehearse(chain)
                    if plan:
                        paths.append(plan)
                elif len(chain)<depth:
                    walk(c.outcome,chain)
        walk(before[axis],())
        return tuple(paths)

    def rehearse(self, chain):
        # A temporary pair of weights per imagined step, charged to fast.
        # Separate channels propagate the probability of any benefit / harm.
        mem = self.memory
        if mem.used+len(chain)>mem.limit:
            return None
        keys = [('_thought',i) for i in range(len(chain))]
        try:
            for k in keys:
                mem.fast[k] = [0.,0.]
                mem.check()
            for _ in range(6):
                for i in reversed(range(len(chain))):
                    c = chain[i][1]
                    future = mem.fast[keys[i+1]] if i+1<len(keys) else (0.,0.)
                    weights = mem.fast[keys[i]]
                    for j,value in enumerate((c.benefit,c.harm)):
                        target = value+(1-value)*future[j]
                        weights[j] += (.5+.45*c.rate)*(target-weights[j])
            benefit,harm = mem.fast[keys[0]]
            return Path(tuple((m,c.outcome) for m,c,_,_ in chain),benefit,harm,
                        min(q for *_,q in chain),chain[-1][2])
        finally:
            for k in keys:
                mem.fast.pop(k,None)

    def decide(self, before, goal, requested=True):
        if self.memory.locked:
            return Verdict('QUARANTINE','disconnect',False)
        if self.pending:
            return Verdict('SILENCE','wait',False)
        if goal is None:
            return Verdict('ACT','unknown',True) if requested else Verdict('SILENCE','wait',False)
        options = self.alternatives(before,goal)
        if not options:
            return Verdict('SILENCE','wait',False)
        return self.choose(options,requested)

    def choose(self, options, requested):
        # The two channels meet only here. Waiting has utility zero.
        def utility(p):
            return self.trust*p.confidence*p.benefit-self.loss*p.harm
        safe = [p for p in options if p.confidence>=.80 and p.harm<.25 and utility(p)>.1]
        if safe:
            p = max(safe,key=utility)
            return Verdict('ACT','plan',requested,p,p.steps[0][0])
        probes = [p for p in options if .3<=p.confidence<.8 and p.harm<.04 and utility(p)>.1]
        if probes:
            p = max(probes,key=utility)
            return Verdict('PROBE','test',False,p,p.steps[0][0])
        best = max(options,key=utility)
        if requested and all(p.harm>.60 and p.confidence>=.8 for p in options):
            return Verdict('ACT','refuse',True,best)
        return Verdict('SILENCE','abstain',False,best)

    def dispatch(self, before, goal, requested=False):
        verdict = self.decide(before,goal,requested)
        if verdict.motor is None:
            return verdict,None
        token = (self.session,self.memory.clock)
        self.pending = (token,before,verdict.motor)
        return verdict,token

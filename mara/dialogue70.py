"""Cooperative, clock-driven incremental forecasts over the learned world."""
from dataclasses import asdict, dataclass, fields
from math import isfinite

from .contracts import unit
from .dialogue48 import STEP
from .dialogue65 import GAMMA, WORKSPACE, code, utility
from .dialogue69 import Core69

MODES = ("serial","round_robin","excitation","plastic")
CAP = 40
RESERVE = 11  # eight source estimates, dispatch state and two scratch vectors
SWITCH = .001
QUANTUM = .003


@dataclass
class Source:
    good: float = .5
    bad: float = .5
    surprise: float = 0.


@dataclass
class Job:
    number: int
    state: int
    action: int
    horizon: int
    activation: float
    born: int
    frontier: list
    progress: int = 0
    first: int = 0
    last: int = 0
    fatigue: float = 0.
    good: float = 0.
    bad: float = 0.
    cost: float = 0.
    switches: int = 0
    resumes: int = 0

    @property
    def done(self):
        return self.progress==self.horizon

    def check(self,now):
        code(self.state)
        code(self.action)
        unit(self.activation)
        if (any(type(v)!=int or v<0 for v in (self.number,self.horizon,self.born,
                self.progress,self.first,self.last,self.switches,self.resumes))
                or not 1<=self.horizon<=32 or not self.number or self.progress>self.horizon
                or self.born>now or self.switches>self.progress or self.resumes>self.switches
                or (self.progress==0 and (self.first or self.last))
                or (self.progress and not self.born<self.first<=self.last<=now)
                or self.last-self.first+1<self.progress
                or type(self.frontier)!=list or len(self.frontier)!=8):
            raise ValueError("invalid continuation")
        for v in self.frontier:
            unit(v)
        if sum(self.frontier)>1.000001:
            raise ValueError("invalid probability mass")
        for v in (self.good,self.bad,self.cost,self.fatigue):
            if type(v) not in (int,float) or not isfinite(v) or not 0<=v<=32:
                raise ValueError("invalid partial forecast")
        if abs(self.cost-self.progress*QUANTUM-self.switches*SWITCH)>1e-8:
            raise ValueError("invalid dispatch cost")


class Core70(Core69):
    def __init__(self,*args,attention="plastic",**kw):
        super().__init__(*args,**kw)
        if attention not in MODES or not self.memory.room(RESERVE,optional=True):
            raise ValueError("invalid attention mode or budget")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.attention = attention
        self.sources = [Source() for _ in range(8)]
        self.jobs = {}
        self.serial = self.running = self.ticks = 0

    def signal(self,state,action,horizon,activation):
        """Return a handle, or None for backpressure without dropping existing jobs."""
        code(state)
        code(action)
        unit(activation)
        if type(horizon)!=int or not 1<=horizon<=32:
            raise ValueError("expected 1..32 steps")
        if len(self.jobs)>=CAP or not self.memory.room(WORKSPACE+1,optional=True):
            return None
        self.serial += 1
        mass = [0.]*8
        mass[state] = 1.
        self.jobs[self.serial] = Job(self.serial,state,action,horizon,activation,self.ticks,mass)
        self.memory.context_slots += 1
        self.memory.check()
        return self.serial

    def _priority(self,j):
        s = self.sources[j.state]
        waiting = self.ticks-(j.last or j.born)
        drive = (.05+j.activation)*(1+.025*waiting)
        value = (1+s.good)/(1+1.25*s.bad)
        expense = QUANTUM*(j.horizon-j.progress)/(self.energy+.05)
        return drive*(1+s.surprise)*value/(1+j.fatigue+expense)

    def _next(self,active):
        if self.attention=="serial":
            return min(active,key=lambda j:j.number)
        if self.attention=="round_robin":
            return min(active,key=lambda j:(j.last or j.born,j.number))
        if self.attention=="excitation":
            return max(active,key=lambda j:j.activation)
        return max(active,key=self._priority)

    def _propagate(self,j):
        # First action is supplied by the caller. Subsequent states follow
        # the best observed TD action, with no hypothetical world writes.
        nxt = [0.]*8
        for state,mass in enumerate(j.frontier):
            if not mass:
                continue
            if not j.progress:
                r = self.experience.get((state,j.action))
            else:
                r = max((v for (s,a),v in self.experience.items() if s==state),
                        key=lambda v:utility((v.q_good,v.q_bad)),default=None)
            if r is None:
                continue
            scale = mass*GAMMA**j.progress
            j.good += scale*r.benefit
            j.bad += scale*r.harm
            for i,p in enumerate(r.probabilities[:8]):
                nxt[i] += mass*p
        j.frontier = nxt

    def _dispatch(self):
        active = [j for j in self.jobs.values() if not j.done]
        if not active:
            self.running = 0
            return
        for j in active:
            j.fatigue *= .76
        j = self._next(active)
        switch = int(self.running!=0 and self.running!=j.number)
        cost = QUANTUM+SWITCH*switch
        if self.energy<cost:
            return
        self._propagate(j)
        j.first = j.first or self.ticks
        j.last = self.ticks
        j.resumes += switch*int(j.progress>0)
        j.switches += switch
        j.progress += 1
        j.cost += cost
        j.fatigue += .85
        self.running = j.number
        self.field.energy -= cost
        self.chemistry.exert(cost)

    def _needs_dispatch(self):
        return any(not j.done for j in self.jobs.values())

    def advance_ns(self,delta):
        if type(delta)!=int or delta<0 or self.elapsed_ns+delta>=2**63:
            raise ValueError("invalid elapsed nanoseconds")
        end = self.elapsed_ns+delta
        while self.elapsed_ns//STEP<end//STEP and self._needs_dispatch():
            super().advance_ns(STEP-self.elapsed_ns%STEP)
            self.ticks += 1
            self._dispatch()
        remaining = end//STEP-self.elapsed_ns//STEP
        if remaining:
            self.running = 0
            self.ticks += remaining
        if end>self.elapsed_ns:
            super().advance_ns(end-self.elapsed_ns)

    def inspect_jobs(self):
        return [asdict(j) for j in self.jobs.values()]

    def release(self,number):
        """Cancel or collect a job without inventing an outcome."""
        if type(number)!=int or number not in self.jobs:
            raise ValueError("unknown job")
        j = self.jobs.pop(number)
        self.memory.context_slots -= 1
        return j

    def resolve(self,number,benefit,harm):
        """Consume one completed job with external feedback on its usefulness."""
        unit(benefit)
        unit(harm)
        if type(number)!=int or number not in self.jobs or not self.jobs[number].done:
            raise ValueError("expected a completed job")
        j = self.release(number)
        if self.attention=="plastic" and not self.locked:
            s = self.sources[j.state]
            error = (abs(benefit-s.good)+abs(harm-s.bad))/2
            s.surprise += .3*(error-s.surprise)
            rate = min(1.,self.eta*self.chemistry.plasticity)
            s.good += rate*(benefit-s.good)
            s.bad += rate*(harm-s.bad)
        return j.good,j.bad

    def dump_internal(self):
        return dict(version=70,base=super().dump_internal(),attention=self.attention,
                    serial=self.serial,running=self.running,ticks=self.ticks,
                    sources=[asdict(s) for s in self.sources],jobs=self.inspect_jobs())

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=70:
            return super().restore_internal(data)
        if (set(data)!={"version","base","attention","serial","running","ticks","sources","jobs"}
                or type(data["base"])!=dict or data["base"].get("version")!=69
                or data["attention"] not in MODES or type(data["sources"])!=list
                or len(data["sources"])!=8 or type(data["jobs"])!=list or len(data["jobs"])>CAP
                or any(type(data[k])!=int or data[k]<0 for k in ("ticks","serial","running"))
                or data["running"]>data["serial"]):
            raise ValueError("invalid attention snapshot")
        super().restore_internal(data["base"])
        if not self.memory.room(len(data["jobs"]),optional=True):
            raise ValueError("attention exceeds budget")
        self.attention = data["attention"]
        self.serial,self.running,self.ticks = data["serial"],data["running"],data["ticks"]
        for i,row in enumerate(data["sources"]):
            if type(row)!=dict or set(row)!={"good","bad","surprise"}:
                raise ValueError("invalid attention source")
            for v in row.values():
                unit(v)
            self.sources[i] = Source(**row)
        for row in data["jobs"]:
            if type(row)!=dict or set(row)!={f.name for f in fields(Job)}:
                raise ValueError("invalid attention job")
            j = Job(**row)
            j.check(self.ticks)
            if j.number in self.jobs or j.number>self.serial:
                raise ValueError("invalid job number")
            j.frontier = j.frontier.copy()
            self.jobs[j.number] = j
            self.memory.context_slots += 1
        self.memory.check()

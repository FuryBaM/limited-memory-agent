"""Bridge learned transition activity to the cooperative attention queue."""
from dataclasses import asdict, dataclass
from math import exp
from random import Random

from .contracts import unit
from .dialogue49 import transitions
from .dialogue65 import stream_seed
from .dialogue70 import Core70, QUANTUM
from .sequence import normalize

LIMIT = 4
HORIZON = 5
RESERVE = LIMIT+3  # cursors, transient event, sampler and counters


@dataclass
class Cursor:
    speaker: str
    cue: str
    value: str
    strength: float


class Core71(Core70):
    def __init__(self,*args,initiation=1.,feedback_gain=.32,**kw):
        unit(initiation)
        unit(feedback_gain)
        super().__init__(*args,**kw)
        if not self.memory.room(RESERVE,optional=True):
            raise ValueError("insufficient budget for endogenous attention")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.initiation = initiation
        self.feedback_gain = feedback_gain
        self.cursors = {}
        self.event = None
        self.started = self.completed = self.faded = 0
        self.internal_cost = 0.

    def _needs_dispatch(self):
        return (super()._needs_dispatch() or
                bool(self.initiation and not self.locked and transitions(self.associative)))

    def _available(self,sid):
        s = self.memory.speakers.get(sid)
        return bool(s and not s.locked and not s.cold and not self.locked)

    def _edges(self):
        return [r for r in transitions(self.associative) if self._available(r.speaker)]

    def _rng(self,channel):
        return Random(stream_seed(self.field.seed,("attention",self.ticks,channel)))

    def _spawn(self,rows):
        if not rows or len(self.cursors)>=LIMIT or not self.initiation:
            return
        busy = {(c.speaker,c.cue,c.value) for c in self.cursors.values()}
        weights = [r.inner[1]**3*r.strength*(1+r.inner[3])/(1+r.inner[2])
                   * ((r.speaker,r.cue,r.value) not in busy) for r in rows]
        rate = self.initiation*self.energy*sum(weights)/(1+len(self.cursors))
        rng = self._rng("spawn")
        # Sample a bounded competing hazard. No semantic labels or clock schedule.
        if rng.random()>=1-exp(-rate):
            return
        row = rng.choices(rows,weights)[0]
        # The cursor supplies the semantic transition instead of a numeric action.
        key = super().signal(0,0,HORIZON,row.inner[1])
        if key is not None:
            # The internal signal arrives at the start of this quantum.
            self.jobs[key].born = self.ticks-1
            self.cursors[key] = Cursor(row.speaker,row.cue,row.value,1.)
            self.started += 1

    def _priority(self,j):
        if j.number not in self.cursors:
            return super()._priority(j)
        waiting = self.ticks-(j.last or j.born)
        expense = QUANTUM*(j.horizon-j.progress)/(self.energy+.05)
        return (.05+j.activation)*(1+.025*waiting)/(1+j.fatigue+expense)

    def release(self,number):
        j = super().release(number)
        if self.cursors.pop(number,None) is not None:
            self.faded += 1
        return j

    def new_session(self,speaker_id):
        result = super().new_session(speaker_id)
        for k,c in list(self.cursors.items()):
            if c.speaker==speaker_id:
                self.release(k)
        return result

    def _propagate(self,j):
        c = self.cursors.get(j.number)
        if c is None:
            return super()._propagate(j)
        rows = [r for r in self._edges() if r.speaker==c.speaker]
        edge = next(r for r in rows if (r.cue,r.value)==(c.cue,c.value))
        c.strength *= edge.strength
        targets = [r for r in rows if r.cue==normalize(edge.value)]
        # Only reversible activity is written, never the external pulse or evidence.
        drive = self.feedback_gain*c.strength*j.activation/max(1,len(targets))
        injected = 0.
        for r in targets:
            pulse,a,fatigue,facilitation = r.inner
            add = (1-a)*drive
            r.inner = (pulse,a+add,fatigue,facilitation)
            injected += add
        self.event = dict(tick=self.ticks,number=j.number,speaker=c.speaker,
                          cue=c.cue,value=c.value,step=j.progress+1,
                          strength=c.strength,injected=injected)
        if not targets:
            j.horizon = j.progress+1
        else:
            weights = [r.strength*(.1+r.inner[1]) for r in targets]
            successor = self._rng("branch").choices(targets,weights)[0]
            c.cue,c.value = successor.cue,successor.value
            j.activation *= .5+.5*edge.strength

    def _dispatch(self):
        self.event = None
        rows = self._edges()
        keys = {(r.speaker,r.cue,r.value) for r in rows}
        for k,c in list(self.cursors.items()):
            j = self.jobs[k]
            j.activation *= .94
            fade = .10*(1-j.activation)
            if (c.speaker,c.cue,c.value) not in keys or self._rng(k).random()<fade:
                self.release(k)
        self._spawn(rows)
        energy = self.energy
        super()._dispatch()
        if self.event:
            self.internal_cost += energy-self.energy
            k = self.event["number"]
            j = self.jobs[k]
            self.event.update(done=j.done,resumes=j.resumes)
            if j.done:
                del self.cursors[k]
                super().release(k)
                self.completed += 1

    def dump_internal(self):
        return dict(version=71,base=super().dump_internal(),initiation=self.initiation,
                    feedback_gain=self.feedback_gain,cursors=[[k,asdict(c)] for k,c in self.cursors.items()],
                    started=self.started,completed=self.completed,faded=self.faded,
                    internal_cost=self.internal_cost)

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=71:
            return super().restore_internal(data)
        if (set(data)!={"version","base","initiation","feedback_gain","cursors","started",
                        "completed","faded","internal_cost"}
                or type(data["base"])!=dict or data["base"].get("version")!=70
                or type(data["cursors"])!=list or len(data["cursors"])>LIMIT
                or any(type(data[k])!=int or data[k]<0 for k in ("started","completed","faded"))
                or data["started"]!=data["completed"]+data["faded"]+len(data["cursors"])):
            raise ValueError("invalid V71 snapshot")
        unit(data["initiation"])
        unit(data["feedback_gain"])
        super().restore_internal(data["base"])
        cost = data["internal_cost"]
        if type(cost) not in (float,int) or not 0<=cost<=self.ticks or data["started"]>self.serial:
            raise ValueError("invalid internal accounting")
        for row in data["cursors"]:
            if type(row)!=list or len(row)!=2 or type(row[0])!=int or type(row[1])!=dict:
                raise ValueError("invalid cursor")
            k,rec = row
            if (k in self.cursors or k not in self.jobs or self.jobs[k].done
                    or self.jobs[k].horizon!=HORIZON or set(rec)!={"speaker","cue","value","strength"}
                    or any(type(rec[f])!=str or not rec[f] for f in ("speaker","cue","value"))):
                raise ValueError("invalid cursor job")
            unit(rec["strength"])
            self.cursors[k] = Cursor(**rec)
        for k in ("initiation","feedback_gain","started","completed","faded","internal_cost"):
            setattr(self,k,data[k])

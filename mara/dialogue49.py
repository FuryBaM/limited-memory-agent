"""V49. Couple the field to time, sensory traces and candidate competition."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from random import Random
from math import exp

from .dialogue48 import Core48, TimedField, DT
from .endogenous import integrate
from .field import digest
from .sequence import NEXT
from .contracts import unit


@dataclass(frozen=True)
class Dynamics:
    spread: float = 1.
    plasticity: float = 1.
    noise: float = .055
    replay: float = 1.

    def __post_init__(self):
        for x in (self.spread, self.plasticity, self.noise, self.replay):
            if type(x) not in (int, float) or not 0 <= x <= 1:
                raise ValueError("invalid dynamics")


def transitions(layer):
    by_role = defaultdict(list)
    for row in layer.semantic.rows:
        by_role[row.role].append(row)
    return by_role[NEXT]


class ResonantField(TimedField):
    def modulate(self, pending, contest):
        # Bias existing candidates only. A silent clock never calls this.
        boost = defaultdict(float)
        for r in self.rows:
            boost[r.value] += r.inner[1]*(1+r.inner[3])
        for answer in contest.activations:
            mass = boost[answer]
            contest.activations[answer] *= 1+.4*mass/(1+mass)
        return super().modulate(pending, contest)

    def record(self, layer, history, output, error, familiarity):
        super().record(layer, history, output, error, familiarity)
        indexed = defaultdict(list)
        for row in transitions(layer):
            indexed[row.speaker, row.cue].append(row)
        for row in indexed[self.sid, self.cue]:
            row.inner = (1., *row.inner[1:])


class Core49(Core48):
    event_type = ResonantField

    def __init__(self, *args, dynamics=Dynamics(), **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(dynamics, Dynamics):
            raise ValueError("invalid dynamics")
        self.dynamics = dynamics
        self.inner_cost = self.conflict = 0.

    def _step(self, index):
        super()._step(index)
        rows = transitions(self.associative)
        cfg = self.dynamics
        rng = Random(digest(self.field.seed, index))
        noise = (rng.uniform(-cfg.noise, cfg.noise) for _ in rows)
        writable = ((1-self.field.frozen)*(1-self.associative.frozen)
                    *(1-self.field.plastic_frozen))
        burn, self.conflict = integrate(rows, DT, self.energy, self.chemistry, cfg.spread,
                                        cfg.plasticity*writable, noise, cfg.replay)
        self.inner_cost = self.energy*(1-exp(-burn))
        self.field.energy -= self.inner_cost
        self.chemistry.adenosine += .16*self.inner_cost*(1-self.chemistry.adenosine)

    def _consolidate(self):
        # Sleep changes facilitation inside integrate, never external evidence.
        pass

    def dump_internal(self):
        return dict(version=49, dynamics=asdict(self.dynamics), cost=self.inner_cost,
                    conflict=self.conflict)

    def restore_internal(self, data):
        if (type(data) is not dict or set(data) != {"version","cost","conflict","dynamics"}
                or data["version"] != 49 or type(data["dynamics"]) is not dict
                or set(data["dynamics"]) != {"spread","plasticity","noise","replay"}):
            raise ValueError("invalid V49 state")
        unit(data["cost"])
        if type(data["conflict"]) not in (float, int) or not 0 <= data["conflict"] <= self.associative.capacity**2:
            raise ValueError("invalid conflict")
        self.dynamics = Dynamics(**data["dynamics"])
        self.inner_cost, self.conflict = data["cost"], data["conflict"]

    def new_session(self, speaker_id):
        result = super().new_session(speaker_id)
        for row in transitions(self.associative):
            if row.speaker == speaker_id:
                row.inner = (0., 0., 0., row.inner[3])
        return result

    def activity(self, sid="A"):
        speaker = self.memory.speakers.get(sid)
        if not speaker or speaker.locked or speaker.cold:
            return []
        return [dict(cue=r.cue, prediction=r.value, activation=r.inner[1],
                     adaptation=r.inner[2], facilitation=r.inner[3])
                for r in transitions(self.associative) if r.speaker == sid]

"""Local policy experiments. Only scalar observations enter this module."""
from .slots import columnar, Columns, Rows
from dataclasses import dataclass, replace
from types import MappingProxyType

LIMIT = 100
RECONFIG_COST = .004
RESERVE = .05
BOUNDS = MappingProxyType(dict(energy_guard=(-.30, .30), plasticity_rate=(-.45, .45),
                               stress_shift=(-.30, .30), trust_inertia=(-.30, .30)))
AXES = tuple(BOUNDS)
BANDS = ('low', 'mid', 'high')
STRESS = ('calm', 'strain', 'overload')
ASSOC = ('neg', 'neu', 'pos')
Context = tuple[str, str, str, str]


def band(value):
    return 'low' if value < .30 else 'high' if value > .70 else 'mid'


def clip(axis, value):
    lo, hi = BOUNDS[axis]
    return min(hi, max(lo, value))


@dataclass(frozen=True, slots=True)
class Controls:
    energy_guard: float = 0.
    plasticity_rate: float = 0.
    stress_shift: float = 0.
    trust_inertia: float = 0.

    def __post_init__(self):
        for axis, (lo, hi) in BOUNDS.items():
            if not lo <= getattr(self, axis) <= hi:
                raise ValueError('control outside corridor')


@columnar
@dataclass(frozen=True, slots=True)
class Slot:
    offset: float = 0.
    heat: float = 0.
    observations: int = 0
    last_probe: int = 0
    evidence: int = 0


@dataclass(frozen=True, slots=True)
class Trial:
    context: Context
    axis: str
    direction: int
    controls: Controls


class SelfRegulation:
    def __init__(self):
        self.capacity = LIMIT
        self._slots = Rows(Columns(Slot, self.capacity))
        self.streak = 0
        self.changes = 0
        self.enabled = True

    def __len__(self):
        return len(self._slots)

    @property
    def slots(self):
        return MappingProxyType(self._slots)

    @property
    def stress(self):
        return STRESS[0 if self.streak < 2 else 1 if self.streak < 5 else 2]

    def context(self, energy, trust, association):
        return band(energy), self.stress, band(trust), association[:3]

    def tick(self):
        if self.enabled:
            self._slots.store.tick(.995)

    def effective(self, context):
        if not self.enabled:
            return Controls()
        # Nearby internal states share evidence, including an unknown word
        # after a session of familiar inputs. Exact matches have most weight.
        values = {}
        for axis in AXES:
            if axis == 'stress_shift' and context[1] == 'calm':
                continue
            total = mass = 0.
            for (ctx, a), slot in self._slots.items():
                if a != axis or not slot.offset:
                    continue
                distance = sum(x != y for x, y in zip(ctx, context))
                weight = slot.heat * .5**distance
                mass += weight
                total += weight * slot.offset
            values[axis] = clip(axis, total / max(1., mass))
        return Controls(**values)

    def plan(self, context):
        base = self.effective(context)
        if not self.enabled:
            return None
        available = [a for a in AXES if a != 'stress_shift' or context[1] != 'calm']
        def count(axis):
            return self._slots.get((context, axis), Slot()).observations
        axis = min(available, key=count)
        s = self._slots.get((context, axis), Slot())
        # A one-sided test against the zero-cost option: relax a restraint,
        # or increase exploration / learning. No sign is assigned to stress.
        direction = -1 if axis in ('energy_guard', 'trust_inertia') else 1
        if s.observations < 2 or (s.heat < .1 and context[1] == 'calm'):
            direction = 0
        value = getattr(base, axis)
        if direction and clip(axis, value + .04*direction) == value:
            direction = 0
        return Trial(context, axis, direction,
                     replace(base, **{axis: clip(axis, value + .04*direction)}))

    def settle(self, trial, delta, energy):
        """Return the energy debit. A trial never changes the supplied outcome."""
        if not self.enabled or trial is None:
            return 0.
        if trial.axis not in BOUNDS or trial.direction not in (-1, 0, 1):
            raise ValueError('invalid regulation trial')
        self.streak = max(0, min(8, self.streak + (1 if delta <= 0 else -1)))
        key = trial.context, trial.axis
        if key not in self._slots and len(self) == self.capacity:
            del self._slots[self._slots.coldest()]
        old = self._slots.get(key, Slot())
        evidence = old.evidence
        offset = old.offset
        debit = 0.
        if trial.direction and delta:
            vote = trial.direction if delta > 0 else -trial.direction
            evidence = vote if vote * evidence <= 0 else evidence + vote
            if abs(evidence) >= 2:
                proposed = clip(trial.axis, offset + .06 * vote)
                if proposed != offset and energy >= RESERVE + RECONFIG_COST:
                    offset = proposed
                    self.changes += 1
                    debit = RECONFIG_COST
                evidence = 0
        heat = min(20., old.heat + .1 + abs(delta))
        self._slots[key] = Slot(offset, heat, old.observations + 1, trial.direction, evidence)
        return debit

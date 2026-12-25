"""Personal action returns. No transfer between identities."""
from dataclasses import dataclass, replace
from types import MappingProxyType

LIMIT = 64
ACTIONS = ('engage', 'pushback', 'refuse', 'brush_off', 'silence', 'initiate')


@dataclass(frozen=True, slots=True)
class Tactic:
    expected_delta: float
    heat: float
    observations: int


class SpeakerTactics:
    def __init__(self):
        self._slots = {}

    @property
    def slots(self):
        return MappingProxyType(self._slots)

    def __len__(self):
        return len(self._slots)

    def tick(self):
        for key, slot in self._slots.items():
            self._slots[key] = replace(slot, heat=slot.heat*.995)

    def settle(self, sid, action, delta):
        key = sid, action
        s = self._slots.get(key)
        if s is None:
            if len(self) >= LIMIT:
                del self._slots[min(self._slots, key=lambda k: self._slots[k].heat)]
            s = Tactic(0., 0., 0)
        n = s.observations + 1
        mean = s.expected_delta + max(.2, 1/n)*(delta-s.expected_delta)
        self._slots[key] = Tactic(mean, min(20., s.heat+1.), n)

    def votes(self, sid):
        result = {}
        for (owner, action), s in self._slots.items():
            if owner == sid and s.observations >= 4:
                result[action] = max(-.02, min(.02, .05*s.expected_delta))*min(1., s.heat/8)
        return result

    def affinity(self, sid):
        engage = self._slots.get((sid, 'engage'))
        start = self._slots.get((sid, 'initiate'))
        # Saturate smoothly so two successful contacts remain distinguishable.
        def bounded(delta):
            return .15 * delta / (.1 + abs(delta))

        value = bounded(engage.expected_delta) if engage else 0.
        if start:
            delta = start.expected_delta
            value += 8 * delta if delta < 0 else bounded(delta)
        return value

"""Local reinforcement of optional openings and context-specific rhythms."""
from .slots import columnar, Columns, Rows
from dataclasses import dataclass
from types import MappingProxyType
from random import Random

def opener_key(key):
    return key.isalpha() and 1 <= len(key) <= 6 and key == key.lower()

RHYTHMS = ('short', 'pause', 'question')
LIMIT = 32


def valid_key(key):
    if not isinstance(key, str):
        return False
    if opener_key(key):
        return True
    parts = key.split('/')
    return (len(parts) == 3 and parts[0] in ('engage', 'refuse', 'pushback', 'brush_off')
            and parts[1] in ('low', 'mid', 'high') and parts[2] in RHYTHMS)


@columnar
@dataclass(slots=True)
class Habit:
    score: float = 0.
    heat: float = 0.
    hits: int = 0

    def strength(self):
        return self.score * self.heat / (1 + self.heat)


class SpeechHabits:
    capacity = LIMIT

    def __init__(self, frozen=False):
        self.frozen = frozen
        self.capacity = LIMIT
        self._entries = Rows(Columns(Habit, self.capacity))

    @property
    def entries(self):
        return MappingProxyType(self._entries)

    def __len__(self):
        return len(self._entries)

    def weights(self):
        return tuple((key, h.score, h.heat, h.hits) for key, h in self._entries.items())

    def dominant(self):
        hot = [k for k, h in self._entries.items() if opener_key(k) and h.strength() > 0]
        return max(hot, key=lambda k: self._entries[k].strength(), default='dry')

    def tick(self):
        if not self.frozen:
            self._entries.store.tick(.993)

    def choose(self, action, surprise, seed, support, openers=()):
        rng = Random(seed)

        def pick(keys):
            # Equal priors, bounded exploration even after a winning streak.
            if rng.random() < .22 / (1 + support):
                return rng.choice(keys)
            return max(keys, key=lambda k: self._entries.get(k, Habit()).strength() + rng.random()*.14)

        rhythm = pick([f'{action}/{surprise}/{r}' for r in RHYTHMS])
        return pick(('dry', *openers)), rhythm.rsplit('/', 1)[1]

    def settle(self, keys, delta):
        if self.frozen:
            return
        for key in keys:
            if not valid_key(key):
                raise ValueError('invalid speech habit')
            if key not in self._entries:
                if len(self) == self.capacity:
                    victim = self._entries.coldest()
                    del self._entries[victim]
                self._entries[key] = Habit()
            h = self._entries[key]
            h.hits += 1
            h.score += .32 * (delta - h.score)
            h.heat = min(20., h.heat + delta) if delta > 0 else (h.heat + .1) * .65

"""Anonymous quantized observations. The process parameters never enter an observation."""
from collections import Counter
from random import Random

from .contracts import ObservationInput, unit
from .signals import AXES, ChannelState
from .world_v15 import WorldEnv, grow  # V15 API


class EmergentWorldEnv:
    def __init__(self, seed=0, profile=None):
        rng = Random(seed)
        # Multiple observable states per source. No identifier or return rate in a state.
        patterns = [
            [('low','none','mid','steady'), ('mid','none','mid','steady'),
             ('low','none','low','steady')],
            [('high','sharp','low','shifting'), ('mid','sharp','low','shifting'),
             ('high','sharp','mid','shifting')],
            [('high','none','low','shifting'), ('mid','mild','low','shifting'),
             ('high','mild','low','shifting')],
            [('low','none','high','steady'), ('mid','none','high','steady')],
        ]
        rates = [.99, .56, .38]
        rng.shuffle(rates)
        rates.append(0.)
        order = list(range(len(patterns)))
        rng.shuffle(order)
        self.channels = tuple(f'ch_{i}' for i in order)
        self.patterns = dict(zip(self.channels, patterns))
        self.rates = dict(zip(self.channels, rates))
        if profile is not None:
            for channel, rate in profile.items():
                self.set_rate(channel, rate)
        self._random = {ch: Random(rng.getrandbits(64)) for ch in self.channels}
        self.channels = tuple(sorted(self.channels))
        self._position = {ch: 0 for ch in self.channels}
        self._scheduler = rng
        self._queue = []
        self._advance()

    def set_rate(self, channel, rate):
        unit(rate)
        if channel not in self.rates:
            raise ValueError('invalid channel or rate')
        self.rates[channel] = rate

    def _advance(self):
        if not self._queue:
            self._queue = list(self.channels)
            self._scheduler.shuffle(self._queue)
        self.channel = self._queue.pop()

    def observe(self):
        ch = self.channel
        signal = self.patterns[ch][self._position[ch]]
        return ObservationInput(ch, features=ChannelState(zip(AXES, signal)))

    def step(self, action):
        if action not in ('engage','brush_off','pushback','refuse','silence'):
            raise ValueError('unknown action')
        ch = self.channel
        rng = self._random[ch]
        if action == 'engage' and rng.random() < self.rates[ch]:
            size = len(self.patterns[ch])
            self._position[ch] = (self._position[ch] + rng.randrange(1, size)) % size
        self._advance()
        return self.observe()


def grow_emergent(core, steps, seed=0, profile=None, *, world=None):
    if type(steps) is not int or steps < 0:
        raise ValueError('invalid steps')
    if world is None:
        world = EmergentWorldEnv(seed, profile)
    counts = {ch: Counter() for ch in sorted(world.channels)}
    obs = world.observe()
    for _ in range(steps):
        result = core.process(obs)
        if 'capacity' in result.reason_nodes:
            raise ValueError('insufficient memory for another source')
        action = core.field.last_action or 'silence'
        counts[obs.speaker_id][action] += 1
        obs = world.step(action)
    return counts

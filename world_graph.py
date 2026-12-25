"""V5. Bounded action-outcome graph. No simulator, language or phase imports."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations
import random


@dataclass(slots=True)
class Edge:
    good: float
    bad: float
    last: int

    def counts(self, now, decay):
        scale = decay ** (now - self.last)
        return self.good * scale, self.bad * scale


@dataclass(frozen=True)
class Forecast:
    probability: float
    condition: tuple
    support: float
    layer: str

    @property
    def action(self):
        # Touch yields +1 or -1. Passing is worth zero.
        return 'touch' if self.probability > 0.5 else 'pass'


class Graph:
    """One slot per condition -> touch -> {benefit, harm} distribution."""
    def __init__(self, name, capacity, decay):
        self.name = name
        self.capacity = capacity
        self.decay = decay
        self.edges = {}
        self.clock = 0
        self.evictions = 0
        self.errors = deque(maxlen=20)
        self.selected = None
        self.dirty = True

    @property
    def surprise(self):
        return sum(self.errors) / len(self.errors) if self.errors else 0.

    def observe(self, forecast, outcome):
        # Pre-update error, including predictions from the inactive graph.
        self.errors.append(abs(forecast.probability - outcome))

    def learn(self, observation, candidates, outcome):
        self.clock += 1
        self.dirty = True
        for fields in candidates:
            key = fields, tuple(observation[i] for i in fields)
            edge = self.edges.get(key)
            if edge is None:
                if len(self.edges) == self.capacity:
                    victim = min(self.edges, key=lambda k: self.edges[k].last)
                    del self.edges[victim]
                    self.evictions += 1
                edge = self.edges[key] = Edge(0, 0, self.clock)
            good, bad = edge.counts(self.clock, self.decay)
            edge.good = good + outcome
            edge.bad = bad + 1 - outcome
            edge.last = self.clock

    def select(self):
        if not self.dirty:
            return self.selected
        # Each candidate partitions the same observations into contexts.
        # Penalize mixed outcomes and many independently fitted parameters.
        groups = {}
        for (fields, _), edge in self.edges.items():
            good, bad = edge.counts(self.clock, self.decay)
            n = good + bad
            if n < 1e-9:
                continue
            total, loss, size = groups.get(fields, (0, 0, 0))
            groups[fields] = total + n, loss + good * bad / n, size + 1
        def score(fields):
            n, loss, size = groups[fields]
            return ((loss + 0.5 * size) / n, len(fields), fields)
        self.selected = min(groups, key=score, default=None)
        self.dirty = False
        return self.selected

    def predict(self, observation):
        fields = self.select()
        if fields is not None:
            values = tuple(observation[i] for i in fields)
            edge = self.edges.get((fields, values))
            if edge:
                good, bad = edge.counts(self.clock, self.decay)
                return Forecast((good+1)/(good+bad+2), tuple(zip(fields, values)),
                                good+bad, self.name)
        return Forecast(0.5, (), 0., self.name)


class Agent:
    def __init__(self, seed, mode='dual'):
        if mode not in ('exact','single','fast','dual'):
            raise ValueError(mode)
        self.mode = mode
        self.rng = random.Random(seed)
        self.fast = Graph('fast', 100 if mode == 'dual' else 200, 0.96)
        self.archive = Graph('archive', 100, 1) if mode == 'dual' else None
        self.layers = [self.fast] + ([self.archive] if self.archive else [])
        self.candidates = None
        self.contacts = 0
        self.locked = False

    @property
    def used(self):
        return sum(len(layer.edges) for layer in self.layers)

    def forecasts(self, observation):
        return [layer.predict(observation) for layer in self.layers]

    def predict(self, observation):
        predictions = self.forecasts(observation)
        if not self.archive:
            return predictions[0]
        # A high error on both sides still permits the better supported choice.
        order = sorted(range(2), key=lambda i: (self.layers[i].surprise, -predictions[i].support))
        return next((predictions[i] for i in order if predictions[i].support), predictions[0])

    def act(self, observation):
        pred = self.predict(observation)
        if not pred.support:
            return 'touch'
        # A known pass has no information value. Occasionally test a risky prediction.
        explore = 0.10 + 0.30 * self.fast.surprise
        return 'touch' if self.rng.random() < explore else pred.action

    def feedback(self, observation, action, reward):
        if action == 'pass':
            return
        if action != 'touch' or reward not in (-1, 1):
            raise ValueError('expected touch and a signed outcome')
        if self.candidates is None:
            indices = tuple(range(len(observation)))
            orders = (1,) if self.mode == 'single' else (1, 2)
            self.candidates = ([indices] if self.mode == 'exact' else
                               [s for n in orders for s in combinations(indices, n)])
        outcome = int(reward > 0)
        self.contacts += 1
        for layer, pred in zip(self.layers, self.forecasts(observation)):
            layer.observe(pred, outcome)
        self.fast.learn(observation, self.candidates, outcome)
        if self.archive:
            a = self.archive
            self.locked = len(a.errors) == a.errors.maxlen and (
                a.surprise > 0.4 or a.surprise > self.fast.surprise + 0.10)
            if not self.locked:
                a.learn(observation, self.candidates, outcome)
        if self.used > 200:
            raise RuntimeError('edge budget exceeded')

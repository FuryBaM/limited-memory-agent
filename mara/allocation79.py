"""Online value of extra computation, credited only on the next external input."""
from dataclasses import asdict, dataclass
from math import hypot, isfinite, log, sqrt

from .dialogue70 import QUANTUM
from .language77 import key, spans

SEARCH = 3 * QUANTUM
OPS = ("write", "search")


def forecast(word, support):
    return (key(word) if word else 0, support)


def loss(prediction, target):
    # Squared error of a single nonzero score against a one-hot target.
    candidate, score = prediction
    return 1 + score*score - 2*score*(candidate == target)


@dataclass
class Estimate:
    mass: float = 0.
    gain: float = 0.

    def update(self, weight, benefit):
        self.mass += weight
        self.gain += weight * (benefit-self.gain) / (4 + self.mass)


class Allocation:
    """Two endpoints of a linear interpolation over lexical familiarity per arm."""
    def __init__(self):
        self.values = {op: [Estimate(), Estimate()] for op in OPS}
        self.price = SEARCH
        self.pending = None

    def settle(self, words):
        pending, self.pending = self.pending, None
        if not pending or not words:
            return None
        op, known, before, after, unchanged = pending
        target = key(words[-1])
        # Both actions are evaluated on the same two forecasts. Each changes one.
        common = loss(unchanged, target)
        error = (loss(before, target) + common) / 2
        observed = (loss(after, target) + common) / 2
        benefit = error - observed
        for estimate, weight in zip(self.values[op], (1-known, known)):
            estimate.update(weight, benefit)
        return dict(op=op, baseline=error, observed=observed, gain=benefit)

    def bids(self, known, energy, prices=None):
        prices = prices or dict(write=self.price, search=SEARCH)
        bids = {"save": 0.}
        trials = sum(v.mass for pair in self.values.values() for v in pair)
        for op in OPS:
            value = sum(w*(v.gain + .35*sqrt(log(2+trials)/(4+v.mass)))
                        for w, v in zip((1-known, known), self.values[op]))
            if energy > 0 and prices[op] <= energy:
                bids[op] = value - prices[op]/energy
        return bids

    def begin(self, layer, text, energy):
        words = spans(text)
        credit = self.settle(words)
        known = sum(key(w) in layer.traces for w in words)/max(1, len(words))
        bids = self.bids(known, energy)
        op = max(bids, key=bids.get) if words else "save"
        direct = layer.recall(text, bridge=False)
        response = direct
        if op == "search":
            response = layer.recall(text)
            prefix = layer.recall(" ".join(words[:-1]), bridge=False)
            self.pending = (op, known, forecast(*direct), forecast(*response), forecast(*prefix))
        return dict(op=op, known=known, energy=energy, bids=bids, credit=credit,
                    cost=SEARCH if op=="search" else 0.), response

    def write(self, layer, text, decision, energy, config):
        # Test the displacement on temporary packed buffers before committing.
        prefix = " ".join(spans(text)[:-1])
        before = forecast(*layer.recall(prefix, bridge=False))
        unchanged = forecast(*layer.recall(text, bridge=False))
        saved = layer.weights, layer.context, layer.alphabet, layer.traces
        layer.weights = type(layer.weights).from_buffer_copy(layer.weights)
        layer.context = type(layer.context).from_buffer_copy(layer.context)
        layer.traces = layer.traces.copy()
        committed = False
        try:
            change = layer.metered_learn(text)
            cost = min(config.max_extra_cost, config.delta_w_scale*hypot(*change))
            self.price += .25*(cost-self.price)
            if cost > energy:
                decision["op"] = "save"
                decision["rejected_cost"] = cost
                return (0., 0.)
            after = forecast(*layer.recall(prefix, bridge=False))
            self.pending = ("write", decision["known"], before, after, unchanged)
            decision["cost"] = cost
            committed = True
            return change
        finally:
            if not committed:
                layer.weights, layer.context, layer.alphabet, layer.traces = saved

    def dump(self):
        return dict(price=self.price, values={k:[asdict(v) for v in pair]
                    for k, pair in self.values.items()}, pending=self.pending)

    @classmethod
    def restore(cls, data):
        def valid(x, lo, hi):
            return type(x) in (float, int) and lo <= x <= hi and isfinite(x)
        if (type(data)!=dict or set(data)!={"price","values","pending"}
                or not valid(data["price"],0,1e100) or type(data["values"])!=dict
                or set(data["values"])!=set(OPS)):
            raise ValueError("invalid allocation")
        state = cls()
        state.price = data["price"]
        for op, rows in data["values"].items():
            if type(rows)!=list or len(rows)!=2:
                raise ValueError("invalid estimates")
            for i, row in enumerate(rows):
                if (type(row)!=dict or set(row)!={"gain","mass"} or
                        not valid(row["mass"],0,1e100) or not valid(row["gain"],-2,2)):
                    raise ValueError("invalid estimate")
                state.values[op][i] = Estimate(**row)
        p = data["pending"]
        if p is not None:
            if (type(p) not in (list,tuple) or len(p)!=5 or p[0] not in OPS or
                    not valid(p[1],0,1) or any(type(t) not in (list,tuple) or len(t)!=2
                    or type(t[0])!=int or not 0<=t[0]<2**32 or not valid(t[1],0,1)
                    for t in p[2:])):
                raise ValueError("invalid forecast")
            state.pending = (p[0],p[1],tuple(p[2]),tuple(p[3]),tuple(p[4]))
        return state

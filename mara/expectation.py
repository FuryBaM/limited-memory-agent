"""Modality-independent, pre-update expectation and delta rule. No text or rewards."""
from dataclasses import dataclass
from math import expm1, fsum, hypot, isfinite

EPS = 1e-8


def normalized(values):
    v = tuple(values)
    if not v or not all(isfinite(x) for x in v):
        raise ValueError("expected a finite nonempty vector")
    norm = hypot(*v)
    if not isfinite(norm):
        raise ValueError("vector norm overflow")
    return tuple(x/norm for x in v) if norm >= EPS else (0.,)*len(v)


@dataclass(frozen=True)
class Memory:
    cue: tuple
    outcome: tuple
    gain: float
    heat: float
    weights: tuple = ()  # row-major residual, shape [out, in]


@dataclass(frozen=True)
class Forecast:
    x: tuple
    activations: tuple
    familiarity: float
    prediction: tuple | None
    confidence: float


@dataclass(frozen=True)
class Update:
    surprise: float | None
    eta: float
    error: tuple


@dataclass(frozen=True)
class Kernel:
    gamma: float = 6.
    k: float = 1.
    lam: float = 3.
    eta_min: float = .04
    eta_max: float = .65

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.gamma, self.k, self.lam)):
            raise ValueError("invalid activation parameters")
        if not 0 <= self.eta_min <= self.eta_max <= 1:
            raise ValueError("invalid learning rates")

    def expect(self, stimulus, memories):
        x = normalized(stimulus)
        n = len(x)
        activations = []
        sums = []
        for entry in memories:
            key, y = normalized(entry.cue), normalized(entry.outcome)
            if not sums:
                sums = [0.]*len(y)
            if len(key) != n or len(y) != len(sums):
                raise ValueError("incompatible memory vectors")
            if not all(isfinite(v) and v >= 0 for v in (entry.gain, entry.heat)):
                raise ValueError("invalid memory magnitude")
            cosine = min(1., max(0., fsum(a*b for a,b in zip(x,key))))
            a = cosine**self.gamma * entry.gain * (entry.heat/(entry.heat+self.k))
            activations.append(a)
            if hasattr(entry.weights, "matvec"):
                if n != 32 or len(y) != 32 or len(entry.weights) != n*len(y):
                    raise ValueError("incompatible sliced matrix")
                if a:
                    shifted = tuple(v+d for v,d in zip(y,entry.weights.matvec(x)))
                    scale = max(1., hypot(*shifted))
                    y = tuple(v/scale for v in shifted)
                w = ()
            else:
                w = tuple(entry.weights)
            if w:
                if len(w) != n*len(y) or not all(isfinite(v) for v in w):
                    raise ValueError("invalid residual matrix")
                if a:
                    # Project onto the unit ball. Normalizing a nearly cancelled
                    # expectation to length one would manufacture certainty.
                    shifted = tuple(v + fsum(w[i*n+j]*u for j,u in enumerate(x))
                                    for i,v in enumerate(y))
                    scale = max(1., hypot(*shifted))
                    y = tuple(v/scale for v in shifted)
            for i,v in enumerate(y):
                sums[i] += a*v
        total = fsum(activations)
        fam = -expm1(-self.lam*total)
        prediction = tuple(v/(total+EPS) for v in sums) if total >= EPS else None
        confidence = fam * min(1., hypot(*prediction)) if prediction else 0.
        return Forecast(x, tuple(activations), fam, prediction, confidence)

    def compare(self, forecast, observed):
        y = normalized(observed)
        if forecast.prediction is None:
            return Update(None, self.eta_max, ())
        if len(y) != len(forecast.prediction):
            raise ValueError("incompatible outcome")
        error = tuple(a-b for a,b in zip(y, forecast.prediction))
        surprise = min(1., hypot(*error)/2)
        eta = self.eta_min + (self.eta_max-self.eta_min)*(1-forecast.familiarity*(1-surprise))
        return Update(surprise, eta, error)

    @staticmethod
    def adjust(weights, forecast, update, index):
        scale = update.eta * forecast.activations[index]
        if not scale or not update.error:
            return weights
        size = len(forecast.x)*len(update.error)
        if weights and len(weights) != size:
            raise ValueError("incompatible matrix")
        if hasattr(weights, "adjusted"):
            return weights.adjusted(forecast.x, update.error, scale)
        delta = (scale*e*x for e in update.error for x in forecast.x)
        return tuple(a+b for a,b in zip(weights or (0.,)*size, delta))

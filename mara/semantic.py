"""Role-conditioned associative recall. No parser, decoder or training labels here."""
from dataclasses import asdict, dataclass
from math import hypot, isfinite
from .contracts import identity, unit
from .synaptic import project


@dataclass(frozen=True)
class Meaning:
    # Single-valued roles. A query describes a sequence of retrieval operations.
    observations: tuple = ()
    cue: str = ""
    roles: tuple = ()
    revision: bool = False


@dataclass(frozen=True)
class Recall:
    answer: str | None = None
    confidence: float = 0.
    steps: tuple = ()
    surprise: float = 0.


@dataclass
class Trace:
    speaker: str
    role: str
    cue: str
    value: str
    strength: float
    salience: float
    pending: bool = True
    activation: float = 0.
    heat: float = 1.
    residual: tuple = ()
    vectors: tuple = ()
    inner: tuple = (0., 0., 0., 0.)

    origin: tuple = ()
    hypothesis: tuple = ()
    inhibition: tuple = ()

    def __post_init__(self):
        for name in ("origin", "hypothesis", "inhibition"):
            v = getattr(self, name)
            if (type(v) not in (tuple, list) or len(v) not in (0, 32)
                    or any(type(x) not in (int, float) or not -1 <= x <= 1 for x in v)
                    or hypot(*v) > 1.0000001):
                raise ValueError("invalid hypothesis vector")
            setattr(self, name, tuple(v))
        for field in (self.speaker, self.role, self.cue, self.value):
            identity(field)
        if type(self.inner) not in (list, tuple) or len(self.inner) != 4:
            raise ValueError("invalid internal activity")
        for component in self.inner:
            unit(component)
        self.inner = tuple(self.inner)
        unit(self.strength)
        unit(self.salience)
        unit(self.activation)
        if type(self.heat) not in (int, float) or not 0 <= self.heat <= 1e6:
            raise ValueError("invalid experience heat")
        if (type(self.residual) not in (list, tuple) or len(self.residual) not in (0, 32*32)
                or any(type(v) not in (int, float) or not isfinite(v) or abs(v) > 1e6 for v in self.residual)):
            raise ValueError("invalid experience matrix")
        self.residual = tuple(self.residual)
        if (type(self.vectors) not in (list, tuple)
                or len(self.vectors) != (64 if self.role == "@vector43" else 0)
                or any(type(v) not in (float, int) or not -1 <= v <= 1 for v in self.vectors)):
            raise ValueError("invalid experience vectors")
        self.vectors = tuple(self.vectors)
        if type(self.pending) is not bool:
            raise ValueError("invalid replay flag")


def vector(cue):
    values = project(cue, 128, 35)
    length = hypot(*values)
    return tuple(v / length for v in values)


class SemanticMemory:
    """Sparse associative weights, with one candidate per slot including its label."""
    def __init__(self):
        self.rows = []

    def matches(self, sid, role, cue):
        key = vector(cue)
        for row in self.rows:
            if (row.speaker, row.role) == (sid, role):
                similarity = sum(x*y for x, y in zip(key, vector(row.cue)))
                if similarity >= .88:
                    yield row, min(1., similarity)

    def recall(self, sid, cue, roles):
        steps = []
        confidence = 1.
        for role in roles:
            scores = {}
            for row, similarity in self.matches(sid, role, cue):
                scores[row.value] = max(scores.get(row.value, 0.), row.strength * similarity)
            ranking = sorted(scores.items(), key=lambda p: -p[1])
            steps.append((role, cue, tuple(ranking)))
            if not ranking:
                return Recall(steps=tuple(steps))
            cue, best = ranking[0]
            margin = best - (ranking[1][1] if len(ranking) > 1 else 0.)
            if best < .45 or margin < .15:
                return Recall(steps=tuple(steps))
            confidence *= best / (1 + sum(v for _, v in ranking[1:]))
        return Recall(cue if steps else None, confidence if steps else 0., tuple(steps))

    def learn(self, sid, meaning, trust, layer):
        peak = 0.
        limit = layer.capacity // 2
        if not limit or layer.frozen or trust < .5:
            return Recall()
        for role, cue, value in meaning.observations:
            trace = Trace(sid, role, cue, value, .55 + .35*trust, .0)
            matches = list(self.matches(sid, role, cue))
            known = next((r for r, _ in matches if r.value == value), None)
            error = 1 - (known.strength if known else 0.)
            peak = max(peak, error)
            for row, sim in matches:
                if row is not known:
                    # A lone conflicting report leaves competing hypotheses.
                    rate = .88 if meaning.revision else .12
                    row.strength *= 1 - rate * sim * trust
                    row.pending = False
            if known:
                known.strength += trust * error * .8
                known.salience = max(known.salience, error)
                known.pending = True
                continue
            trace.salience = error
            self.insert(trace, layer)
        return Recall(surprise=peak)

    def insert(self, trace, layer, *, compete=False):
        limit = layer.capacity // 2
        if not limit or layer.frozen:
            return
        if len(self.rows) >= limit:
            def retention(r):
                return r.strength * (1 + r.salience)
            coldest = min(self.rows, key=retention)
            if compete and retention(trace) <= retention(coldest):
                return
            self.rows.remove(coldest)
        layer.reserve_one()
        self.rows.append(trace)

    def consolidate(self):
        # Rehearse high-information observations once, independently of speech payoff.
        count = 0
        for row in self.rows:
            if row.pending and row.salience >= .4:
                winner = self.recall(row.speaker, row.cue, (row.role,))
                if winner.answer == row.value:
                    row.strength += .25 * row.salience * (1 - row.strength)
                    count += 1
            row.pending = False
            row.salience *= .9
        return count

    def dump(self):
        from .precision import Packed
        def decoded(items):
            return {k: tuple(v) if isinstance(v, Packed) else v for k, v in items}
        return [asdict(row, dict_factory=decoded) for row in self.rows]

    def restore(self, rows, cap):
        if type(rows) is not list or len(rows) > cap:
            raise ValueError("semantic budget exceeded")
        try:
            self.rows = [Trace(**row) for row in rows]
        except TypeError as exc:
            raise ValueError("invalid semantic trace") from exc

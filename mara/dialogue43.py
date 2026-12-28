"""Shared expectation kernel for factual associations and next-turn prediction."""
from dataclasses import dataclass
from math import fsum
from .dialogue41 import chat41
from .dialogue42 import Core42
from .expectation import Kernel, Memory, normalized
from .field import digest
from .contracts import identity
from .semantic import Trace
from .sequence import NEXT, SequenceField, normalize
from .synaptic import project


@dataclass(frozen=True)
class Measurement:
    channel: str
    familiarity: float
    confidence: float
    surprise: float | None
    eta: float | None


@dataclass(frozen=True)
class Turn43:
    text: str
    allowed: bool
    measurements: tuple
    source: str
    action_cost: float
    input_familiarity: float


class UnifiedField(SequenceField):
    kernel = Kernel()

    def __init__(self, core, sid, text):
        super().__init__(core, sid, text)
        self.bank = [r for r in core.associative.semantic.rows if r.speaker == sid]

    def compose(self):
        # Leave the hand-written V42 substitution algorithm out of this experiment.
        return ()

    def encode(self, phrase):
        # Stable coordinate system across token eviction and BrainScale changes.
        # Include order without binding the outcome to a speaker or an action label.
        words = normalize(phrase).split() or [phrase]
        parts = [normalized(project(word, 32, self.layer.seed)) for word in words]
        return normalized(fsum(v/(1+i*.3) for i,v in enumerate(axis)) for axis in zip(*parts))

    def read(self, role, cue):
        rows = [r for r in self.bank if r.role == role]
        entries = (Memory(self.encode(r.cue), self.encode(r.value), r.strength, r.heat, r.residual)
                   for r in rows)
        return rows, self.kernel.expect(self.encode(cue), entries)

    def prepare(self, meaning, frame, text, free, contest, recall):
        self.pending = []
        self.metrics = []
        self.revision = meaning.revision
        # An incoming assertion closes a factual prediction. A free observation
        # closes the prior speaker-local temporal cue. No current outcome in x.
        events = list(meaning.observations)
        if meaning.roles:
            events.extend((role, cue, None) for role, cue, ranking in recall.steps)
        previous = frame.previous if frame else ""
        if free and previous.startswith("42:") and len(text) <= 128 and self.cue:
            events.append((NEXT, previous[3:], text))
        if not events and self.cue:
            events.append((NEXT, self.cue, None))
        forecast = None
        for role, cue, observed in events:
            rows, forecast = self.read(role, cue)
            change = None
            if observed is not None:
                change = self.kernel.compare(forecast, self.encode(observed))
                self.pending.append((role, cue, observed, rows, forecast, change))
            self.metrics.append(Measurement("sequence" if role == NEXT else "fact",
                                            forecast.familiarity, forecast.confidence,
                                            change.surprise if change else None,
                                            change.eta if change else None))
        # The metabolic cost concerns this stimulus. Its forecast may still be open.
        if free:
            _, current = self.read(NEXT, self.cue) if self.cue else ([], None)
            contest.familiarity = current.familiarity if current else 0.
        else:
            current = forecast
            contest.familiarity = min((m.familiarity for m in self.metrics), default=0.)
        self.input_familiarity = contest.familiarity
        if current and current.prediction and (free or meaning.roles):
            for answer, strength in contest.activations.items():
                alignment = fsum(a*b for a,b in zip(current.prediction, self.encode(answer)))
                contest.activations[answer] = strength * max(0., 1 + current.confidence*(alignment-1))

    def commit(self, core, trust):
        layer = core.associative
        if core.field.frozen or layer.frozen:
            return
        for role, cue, value, rows, forecast, change in self.pending:
            apply_update(layer, self.sid, role, cue, value, rows, forecast, change, trust, self.revision)


def apply_update(layer, sid, role, cue, value, rows, forecast, change, trust, revision=False, vectors=()):
    semantic = role != NEXT and not vectors
    matched = False
    for i, row in enumerate(rows):
        a = forecast.activations[i]
        if not a:
            continue
        row.residual = Kernel.adjust(row.residual, forecast, change, i)
        if row.cue != cue:
            continue
        same = row.value == value if vectors else normalize(row.value) == normalize(value)
        if same:
            matched = True
            row.heat = min(1e6, row.heat + 1)
            row.strength += change.eta * trust * (1 - row.strength)
            row.salience = change.surprise or 0.
            row.pending = semantic
        else:
            # Preserve competing evidence unless the speaker corrected it.
            row.strength *= 1 - trust * (.88 if revision else .22*change.eta)
            row.pending = False
    if not matched:
        gain = trust * change.eta if not semantic else .55 + .35*trust
        layer.semantic.insert(Trace(sid, role, cue, value, gain,
                                    change.surprise if change.surprise is not None else 1.,
                                    pending=semantic, vectors=vectors), layer)



class Core43(Core42):
    field_type = UnifiedField

    def tick_idle(self, renderer=None):
        if not self.field.frozen and not self.associative.frozen:
            for row in self.associative.semantic.rows:
                row.heat = max(1e-8, row.heat * .995)
        return super().tick_idle(renderer)

    def hear(self, text, sid="A"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected a non-empty utterance")
        field = self.field_type(self, sid, text)
        turn = chat41(self, sid, text, sequence=field)
        speaker = self.memory.speakers.get(sid)
        visible = speaker and not speaker.locked and not speaker.cold
        return Turn43(turn.text, turn.allowed, tuple(field.metrics) if visible else (),
                      field.sources.get(turn.text, "memory" if turn.text else ""),
                      self.metabolism.last.action_cost, field.input_familiarity if visible else 0.)

    def _sensory_update(self, update):
        return update

    def sense(self, channel, stimulus, observed=None):
        """Raw local features. Each named channel uses its own coordinate system."""
        identity(channel)
        x = features(stimulus)
        layer = self.associative
        role = "@vector43"
        rows = [r for r in layer.semantic.rows if r.role == role and r.speaker == channel]
        samples = (Memory(r.vectors[:32], r.vectors[32:], r.strength, r.heat, r.residual)
                   for r in rows)
        kernel = UnifiedField.kernel
        forecast = kernel.expect(x, samples)
        if observed is None:
            return forecast, None
        y = features(observed)
        update = kernel.compare(forecast, y)
        if any(x) and any(y) and not self.field.frozen and not layer.frozen:
            update = self._sensory_update(update)
            apply_update(layer, channel, role, digest(x), digest(y), rows, forecast, update,
                         1., vectors=x+y)
        return forecast, update


def features(values):
    values = tuple(values)
    if not 1 <= len(values) <= 32:
        raise ValueError("expected 1 to 32 features")
    return normalized(values + (0.,)*(32-len(values)))

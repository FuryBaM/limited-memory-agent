"""Learn transitions from external events and earlier motor activity."""
from collections import defaultdict
from dataclasses import replace
from math import hypot

from .contracts import ObservationInput
from .dialogue43 import Measurement, Turn43, apply_update
from .dialogue44 import Core44, PlasticLinks
from .field import digest
from .lexicon import tokenize
from .semantic import Trace
from .sequence import NEXT, normalize
from .signals import band
from .working import Frame, TTL, remember

CONTEXT = "@context45"


def advance(frame):
    """Tags distinguish what was heard from what the agent actually did."""
    if not frame:
        return ()
    age = TTL - frame.ttl + 1
    if age > 3:
        return ()
    events = [f"{age}x" + digest(frame.previous)]
    if frame.emitted:
        events.append(f"{age}a" + frame.emitted)
    for event in frame.history:
        lag = int(event[0]) + age
        if lag <= 3:
            events.append(str(lag) + event[1:])
    return tuple(events)


def keys(cue, history):
    for event in history:
        lag = int(event[0])
        yield digest(cue, event), .55**(lag-1)


class EventField(PlasticLinks):
    source = "context45"
    frame_history = True
    context_role = CONTEXT
    keys = staticmethod(keys)

    def histories(self, frame):
        return advance(frame), frame.history if frame else ()

    def record(self, layer, history, output, error, familiarity):
        pass

    def modulate(self, pending, contest):
        return pending

    def contextual(self, cue, history):
        rows, forecast = self.read(NEXT, cue)
        weights = dict(self.keys(cue, history))
        groups = defaultdict(list)
        for row in self.bank:
            if row.role == self.context_role and row.cue in weights:
                groups[row.cue].append(row)
        votes = defaultdict(float)
        for key, group in groups.items():
            # A ubiquitous prefix carries little information once it has
            # preceded several alternatives. Weight by concentration above
            # uniform, so irrelevant recent signals don't drown older ones.
            masses = [r.strength*r.heat/(1+r.heat) for r in group]
            total = sum(masses)
            if not total:
                continue
            n = len(group)
            concentration = sum((m/total)**2 for m in masses)
            reliability = (n*concentration-1)/(n-1) if n > 1 else 1.
            for row, mass in zip(group, masses):
                votes[row.value] += weights[key]*mass*max(0., reliability)
        total = sum(votes.values())
        if not total:
            return rows, forecast, {}
        # Pool matching episodes. Incompatible continuations cancel confidence.
        share = total/(total + .15)
        mix = [v*(1-share) for v in forecast.prediction] if forecast.prediction else [0.]*32
        scores = {}
        for answer, mass in votes.items():
            scores[answer] = share*mass/total
            for i,v in enumerate(self.encode(answer)):
                mix[i] += scores[answer]*v
        fam = 1-(1-forecast.familiarity)*(1-share)
        return rows, replace(forecast, prediction=tuple(mix), familiarity=fam,
                             confidence=fam*min(1., hypot(*mix))), scores

    def learn(self, layer, frame, text, pending, trust):
        rows, forecast, change = pending
        apply_update(layer, self.sid, NEXT, frame.previous, text, rows, forecast, change, trust)
        for key, _ in keys(frame.previous, frame.history):
            rate = trust*change.eta
            matched = False
            for row in layer.semantic.rows:
                if (row.speaker, row.role, row.cue) != (self.sid, CONTEXT, key):
                    continue
                if normalize(row.value) == self.cue:
                    matched = True
                    row.strength += rate*(1-row.strength)
                    row.heat = min(1e6, row.heat+1)
                else:
                    row.strength *= 1-rate*.22
            if not matched:
                layer.semantic.insert(Trace(self.sid, CONTEXT, key, text, rate,
                                            change.surprise or 0., pending=False), layer)


class Core45(Core44):
    context_enabled = True
    event_type = EventField

    def hear(self, text, sid="A"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected a non-empty utterance")
        text = " ".join(text.split())
        field = self.event_type(self, sid, text)
        frame = self.memory.working.get(sid)
        if frame and frame.role != "@events45":
            frame = None
        history, prior = field.histories(frame) if self.context_enabled else ((), ())
        pending = None
        if frame and field.cue and len(text) <= 128:
            rows, old, _ = field.contextual(frame.previous, prior)
            change = field.kernel.compare(old, field.encode(text))
            pending = rows, old, change
        _, now, scores = field.contextual(field.cue, history)
        contest = field.competition()
        field.activate(contest)
        contest.familiarity = now.familiarity
        remaining = max(0., 1-sum(scores.values()))
        for answer in contest.activations:
            contest.activations[answer] *= remaining
        for answer, score in scores.items():
            if score > contest.activations.get(answer, 0.):
                field.sources[answer] = field.source
                contest.offer(answer, score)
        if now.prediction:
            for answer in contest.activations:
                alignment = sum(x*y for x,y in zip(now.prediction, field.encode(answer)))
                contest.activations[answer] *= max(0., 1+now.confidence*(alignment-1))
        pending = field.modulate(pending, contest)
        error = pending[2].surprise if pending else None
        features = dict(tokens=tokenize(text), surprise_band=band(error or 0.),
                        repetition=band(now.familiarity), contradiction="none",
                        volatility="steady")
        decision = self._process(ObservationInput(sid, features=features), contest)
        if not contest.receptive:
            return Turn43("", False, (), "", 0., 0.)
        output = contest.output if decision.allow_speech else ""
        if pending and not self.field.frozen and not self.associative.frozen:
            field.learn(self.associative, frame, text, pending, decision.trust_level)
        if self.context_enabled and not self.field.frozen and not self.associative.frozen:
            field.record(self.associative, history, output, error, now.familiarity)
        if 0 < len(field.cue) <= 128:
            remember(self.memory, sid, Frame(role="@events45", cue=digest(field.cue),
                     previous=field.cue, history=history if field.frame_history else (),
                     emitted=digest(normalize(output)) if output else ""))
        metrics = [Measurement("current", now.familiarity, now.confidence, None, None)]
        if pending:
            metrics.append(Measurement("previous", old.familiarity, old.confidence, error, change.eta))
        return Turn43(output, bool(output), tuple(metrics), field.sources.get(output, ""),
                      self.metabolism.last.action_cost, now.familiarity)

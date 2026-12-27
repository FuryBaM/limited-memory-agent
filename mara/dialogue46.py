"""Continuously fading eligibility traces in the existing semantic budget."""
from math import exp

from .dialogue43 import apply_update
from .dialogue45 import Core45, EventField
from .field import digest
from .semantic import Trace
from .sequence import NEXT, normalize

LIVE = "@event46"
LINK = "@link46"


def fade(row, elapsed=1.):
    # Strength carries prediction credit. Repeated excitation raises heat.
    inertia = 1 + 3*row.strength + 2*row.heat/(row.heat+3)
    row.activation *= exp(-elapsed * .20 / inertia)
    row.heat *= .985**elapsed
    row.strength *= .994**elapsed


class FadingField(EventField):
    context_role = LINK
    source = "context46"
    prior = ()
    frame_history = False

    def histories(self, frame):
        # Salience is the eligibility at prediction time, before the last
        # stimulus and its motor output. Neither can explain itself.
        self.live = [r for r in self.bank if r.role == LIVE]
        self.prior = [(r, r.salience) for r in self.live if r.salience] if frame else []
        return [(r, r.activation) for r in self.live if r.activation], self.prior

    @staticmethod
    def keys(cue, history):
        for row, eligibility in history:
            yield digest(cue, row.cue), eligibility

    def learn(self, layer, frame, text, pending, trust):
        rows, forecast, change = pending
        apply_update(layer, self.sid, NEXT, frame.previous, text, rows, forecast, change, trust)
        for event, eligibility in self.prior:
            key = digest(frame.previous, event.cue)
            group = [r for r in layer.semantic.rows
                     if (r.speaker, r.role, r.cue) == (self.sid, LINK, key)]
            matched = next((r for r in group if normalize(r.value) == self.cue), None)
            if group:
                # Credit uses the distribution BEFORE the outcome updates it.
                mass = sum(r.strength for r in group)
                hit = matched.strength/mass if matched and mass else 0.
                event.strength += .24*eligibility*(hit*hit-event.strength)
            rate = trust * change.eta * eligibility
            for row in group:
                if row is matched:
                    row.strength += rate*(1-row.strength)
                    row.heat = min(1e6, row.heat+eligibility)
                else:
                    row.strength *= 1-rate*.45
            if not matched and rate > 0:
                # At capacity an incoming association must beat the coldest
                # incumbent. Tiny residual activity cannot churn a full bank.
                layer.semantic.insert(Trace(self.sid, LINK, key, text, rate,
                                            change.surprise or 0., pending=False), layer, compete=True)

    def record(self, layer, history, output, error, familiarity):
        for row in self.live:
            row.salience = row.activation
            fade(row)
        novelty = 1-familiarity if error is None else error
        excitation = .55 + .25*novelty + .2*familiarity
        for channel, value in (("x", self.cue), ("a", normalize(output))):
            if not value:
                continue
            key = channel + digest(value)
            row = next((r for r in layer.semantic.rows
                        if (r.speaker, r.role, r.cue) == (self.sid, LIVE, key)), None)
            if row is None:
                layer.semantic.insert(Trace(self.sid, LIVE, key, channel, .25+.4*novelty,
                                            0., pending=False, activation=excitation), layer)
            else:
                row.activation += excitation*(1-row.activation)
                row.heat = min(1e6, row.heat+1)
                row.strength += .15*novelty*(1-row.strength)


class Core46(Core45):
    event_type = FadingField

    def _fade_idle(self, row):
        if row.role == LIVE:
            fade(row, 6.)
        else:
            super()._fade_idle(row)

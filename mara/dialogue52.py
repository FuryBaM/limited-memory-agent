"""V52. Inhibit predicted associations without erasing their excitatory trace."""
from collections import defaultdict

from .dialogue51 import Core51, HypothesisField, transitions, DT
from .hypothesis import dot
from .inhibition import load, adapt, fade


class InhibitedField(HypothesisField):
    def guesses(self, cue):
        x = self.encode(cue)
        votes = defaultdict(float)
        total = 0.
        for row in self.rows:
            excitation = max(0., dot(row.hypothesis, x))**2
            total += excitation
            votes[row.value] += excitation/(1+load(row.inhibition, x))
        return {k: v/(.25+total) for k, v in votes.items() if v}

    def plastic_credit(self, row, x, agreement, change, trust):
        credit = super().plastic_credit(row, x, agreement, change, trust)
        inhibition = load(row.inhibition, x)
        if self.writable:
            excitation = max(0., dot(row.hypothesis, x))
            row.inhibition = adapt(row.inhibition, x, excitation, agreement,
                                   change.surprise or 0., trust)
        return credit/(1+inhibition)


class Core52(Core51):
    event_type = InhibitedField

    def _step(self, index):
        super()._step(index)
        if self.field.frozen or self.associative.frozen or self.field.plastic_frozen:
            return
        for row in transitions(self.associative):
            row.inhibition = fade(row.inhibition, DT)

    def signals(self, text, sid="A"):
        """Effective suppression pooled per answer across parallel traces."""
        speaker = self.memory.speakers.get(sid)
        if not speaker or speaker.locked or speaker.cold:
            return {}
        field = self.event_type(self, sid, text)
        raw = HypothesisField.guesses(field, field.cue)
        active = field.guesses(field.cue)
        return {k:dict(excitation=v, inhibition=v/active[k]-1, activity=active[k])
                for k, v in raw.items() if active.get(k)}

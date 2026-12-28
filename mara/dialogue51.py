"""V51. Reversible origin associations, separate from sensory evidence."""
from collections import defaultdict
from dataclasses import replace
from math import exp, hypot

from .dialogue49 import Core49, ResonantField, transitions, DT
from .hypothesis import dot, feedback, step, ZERO
from .sequence import normalize


class HypothesisField(ResonantField):
    def __init__(self, core, sid, text):
        super().__init__(core, sid, text)
        self.writable = 1-core.field.plastic_frozen

    def guesses(self, cue):
        x = self.encode(cue)
        votes = defaultdict(float)
        for r in self.rows:
            votes[r.value] += max(0., dot(r.hypothesis, x))**2
        total = .25+sum(votes.values())
        return {k: v/total for k, v in votes.items() if v}

    def contextual(self, cue, history):
        rows, forecast, scores = super().contextual(cue, history)
        guesses = self.guesses(cue)
        share = .4*sum(guesses.values())
        mixed = [x*(1-share) for x in forecast.prediction or ZERO]
        for word, weight in guesses.items():
            for i, x in enumerate(self.encode(word)):
                mixed[i] += .4*weight*x
        if share:
            forecast = replace(forecast, prediction=tuple(mixed),
                               confidence=min(1., hypot(*mixed)) * forecast.familiarity)
        return rows, forecast, scores

    def modulate(self, pending, contest):
        for word, weight in self.guesses(self.cue).items():
            if .4*weight > contest.activations.get(word, 0.):
                self.sources[word] = "hypothesis51"
            contest.offer(word, .4*weight)
        return super().modulate(pending, contest)

    def plastic_credit(self, row, x, agreement, change, trust):
        return self.writable*max(0., dot(row.hypothesis, x))**2 * agreement

    def learn(self, layer, frame, text, pending, trust):
        x = self.encode(frame.previous)
        y = self.encode(text)
        credit = 0.
        for r in self.rows:
            agreement = min(1., max(0., dot(y, self.encode(r.value))))**4
            credit += self.plastic_credit(r, x, agreement, pending[2], trust)
            r.hypothesis = feedback(r.hypothesis, x, agreement, .65*trust*self.writable)
        rows, forecast, change = pending
        eta = change.eta+(1-change.eta)*credit/(.25+credit)
        super().learn(layer, frame, text, (rows, forecast, replace(change, eta=eta)), trust)


class Core51(Core49):
    event_type = HypothesisField
    hypothesis_cost = 0.

    def _step(self, index):
        super()._step(index)
        self.hypothesis_cost = 0.
        if self.field.frozen or self.associative.frozen or self.field.plastic_frozen:
            return
        rows = transitions(self.associative)
        # Cache fixed projections only for the lifetime of their owning trace.
        cues = {}
        for r in rows:
            key = (self.synaptic.seed, r.cue)
            if getattr(r, "_origin_key", None) != key:
                r._origin_vector = HypothesisField(self, r.speaker, r.cue).encode(r.cue)
                r._origin_key = key
            cues[r.cue] = r._origin_vector
        rate = 4*self.energy*self.chemistry.plasticity*self.dynamics.plasticity*self.dynamics.spread
        burn = step(rows, cues, DT, rate)
        self.hypothesis_cost = self.energy*(1-exp(-burn))
        self.inner_cost += self.hypothesis_cost
        self.field.energy -= self.hypothesis_cost
        self.chemistry.adenosine += .16*self.hypothesis_cost*(1-self.chemistry.adenosine)

    def hypotheses(self, text, sid="A"):
        speaker = self.memory.speakers.get(sid)
        if not speaker or speaker.locked or speaker.cold:
            return {}
        return self.event_type(self, sid, text).guesses(normalize(text))

    def new_session(self, speaker_id):
        result = super().new_session(speaker_id)
        for r in transitions(self.associative):
            if r.speaker == speaker_id:
                r.origin = ()
        return result

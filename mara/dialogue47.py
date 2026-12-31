"""A bounded global physiological state around the V46 local event learner."""
from dataclasses import replace

from .contracts import ObservationInput
from .dialogue46 import Core46, FadingField, LINK
from .homeostasis import Homeostasis, clip
from .sequence import NEXT


def adjusted(change, state):
    return replace(change, eta=clip(change.eta*state.plasticity))


class ModulatedField(FadingField):
    def __init__(self, core, sid, text):
        super().__init__(core, sid, text)
        self.state = replace(core.chemistry)
        self.energy = core.energy

    def modulate(self, pending, contest):
        # Propose a state before competition, commit only on a valid input.
        state = self.state
        state.observe(pending[2].surprise if pending else None, self.energy)
        contest.proposed = state
        if not state.enabled:
            return pending
        scores = contest.activations
        total = sum(scores.values())
        # Disagreement is high when plausible alternatives split the mass.
        conflict = 1-max(scores.values())/total if total else 0.
        uncertainty = conflict*(state.fast_error or 0.)
        contest.effort_factor = state.effort*(1+2*uncertainty)
        for word, weight in scores.items():
            fraction = weight/total if total else 0.
            scores[word] = weight*fraction**(.8*state.acetylcholine)/(1+3*uncertainty)
        if pending:
            rows, forecast, change = pending
            return rows, forecast, adjusted(change, state)

    def keys(self, cue, history):
        for key, weight in super().keys(cue, history):
            yield key, weight*self.state.attention


class Core47(Core46):
    event_type = ModulatedField

    def __init__(self, *args, modulation=True, **kwargs):
        if type(modulation) is not bool:
            raise ValueError("modulation must be bool")
        super().__init__(*args, **kwargs)
        self.chemistry = Homeostasis(enabled=modulation)

    def _process(self, packet, evidence):
        obs = ObservationInput(**packet) if isinstance(packet, dict) else packet
        speaker = self.memory.speakers.get(obs.speaker_id)
        expected = (speaker.benefit, speaker.harm) if speaker else (.5, 0.)
        result = super()._process(obs, evidence)
        if hasattr(evidence, "proposed"):
            self.chemistry = evidence.proposed
            self.chemistry.exert(self.metabolism.last.total_cost)
        if obs.benefit is not None:
            # Surprise is unsigned. Net reward can be zero despite a mismatch.
            error = max(abs(obs.benefit-expected[0]), abs(obs.harm-expected[1]))
            self.chemistry.observe(error, self.energy)
            self._dopamine_pulse = self._outcome_pulse(obs.benefit, obs.harm, *expected)
        return result

    def _outcome_pulse(self, benefit, harm, expected_benefit, expected_harm):
        return self.chemistry.outcome(benefit, harm, expected_benefit, expected_harm)

    def _sensory_update(self, update):
        self.chemistry.observe(update.surprise, self.energy)
        update = adjusted(update, self.chemistry)
        self.chemistry.exert(0.)
        return update

    def tick_idle(self, renderer=None):
        result = super().tick_idle(renderer)
        state = self.chemistry
        state.rest()
        if state.enabled:
            self.field.energy = min(1., self.energy+.05*state.sleep_depth)
            if not self.field.frozen and not self.associative.frozen:
                # Reinforce repeated associations only, never add observations.
                for row in self.associative.semantic.rows:
                    if row.role in (NEXT, LINK):
                        support = max(0., row.heat-1)/(1+row.heat)
                        row.strength += .04*state.sleep_depth*support*(1-row.strength)
        return result

"""V41. A transient competition over experienced strings, including empty output."""
from dataclasses import dataclass, field

from .field import EFFORT, Trace, digest


@dataclass
class Competition:
    cue: str
    activations: dict[str, float] = field(default_factory=dict)
    receptive: bool = False
    output: str = ""
    activation: float = 0.
    weight: float = 0.

    def offer(self, text, strength):
        if text and strength > 0:
            self.activations[text] = max(strength, self.activations.get(text, 0.))

    def opportunity_cost(self, cost, energy):
        return cost * (1 - energy)

    def motor_cost(self, text, scale):
        return EFFORT["engage" if text else "silence"] * scale

    def choose(self, plastic, signal, sid, tokens, trust, risk, surprise, cost_scale):
        # Legacy field labels only account for motor cost. Every distinct
        # (speaker, stimulus, emitted sequence) has its own learned return.
        self.receptive = True
        votes = []
        mass = max(1., sum(self.activations.values()))
        for text, strength in [("", 0.), *sorted(self.activations.items())]:
            motor = "engage" if text else "silence"
            cost = self.motor_cost(text, cost_scale)
            if cost > plastic.energy:
                continue
            context = (*signal, digest("emission41", sid, self.cue, text), plastic.assoc_band)
            key = (context, motor)
            param = plastic._get(key)
            weight = param.weight if param else 0.
            # Strength is sensory support, never an observed reward. Resource
            # scarcity affects a possible emission, including a familiar one.
            drive = strength / mass * trust * (1 - risk) * plastic.energy
            value = weight + drive - self.opportunity_cost(cost, plastic.energy)
            votes.append((value, text, strength, weight, key))
        _, self.output, self.activation, self.weight, winner = max(votes, key=lambda v: v[0])
        if not plastic.frozen and not plastic.plastic_frozen:
            plastic._grow((winner,), 0.)
        param = plastic._get(winner)
        plastic.last_action = winner[1]
        plastic.last_zone = param.zone if param else None
        return Trace((winner,), winner[1], risk, surprise, tokens=tokens)

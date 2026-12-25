"""Measured consequences for dialogue. No text, speaker names or lexical rules."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Baseline:
    energy: float
    trust: float
    friction: float
    profile: float


def dialogue_return(trace, signal, risk, trust, friction, profile, energy):
    """Return gross benefit. The caller charges the actual effort exactly once."""
    before = trace.baseline
    worse = trust < before.trust or risk > trace.risk
    negative = friction <= -.25
    resolved = trace.signature[1] == 'sharp' and signal[1] == 'none'
    if trace.action in ('engage', 'initiate'):
        if worse or negative:
            return 0.
        # A new coordinate has value only if supported by hot working weights.
        # Repetition is sensitive to length and word order, so it cannot
        # distinguish work from a paraphrase.
        changed = signal[:2] != trace.signature[:2] or signal[3] != trace.signature[3]
        gain = profile if changed and profile > trace.effort_cost else 0.
        return max(gain, .7 if resolved else 0.)

    if worse or risk > .15 or negative:
        return 0.
    # Silence itself replenishes energy. That automatic credit is not evidence
    # of relief if the same source keeps sending the same load.
    eased = trace.risk > .15 or resolved or before.friction <= -.25 and friction >= 0
    if not eased:
        return 0.
    recovery = max(0., energy - before.energy)
    return .35 + recovery

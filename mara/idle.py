"""Discrete idle state. All scheduling is external."""
from dataclasses import dataclass
from .outcome import Baseline, dialogue_return

COST = .12
TIMEOUT = 3
COOLDOWN = 8
REGEN = .04


@dataclass(slots=True)
class IdleState:
    ticks: int = 0
    pressure: float = 0.
    cooldown: int = 0
    waiting: str | None = None
    age: int = 0
    previous_energy: float | None = None
    frame_id: str | None = None


@dataclass(frozen=True, slots=True)
class IdleResult:
    action: str = 'silence'
    target_id: str | None = None
    text: str = ''
    prev_delta: float | None = None
    delta_reason: str = 'neutral'


def target(speakers, tactics, regulator):
    candidates = []
    for sid, s in speakers.items():
        if s.locked or s.cold or s.trust < .70 or s.channel_only:
            continue
        ctx = regulator.context(1., s.trust, 'neutral')
        policy = regulator.effective(ctx)
        # Retain learned avoidance even when the immediate stress has cooled.
        shift = regulator.effective(('high', 'overload', ctx[2], 'neu')).stress_shift
        affinity = tactics.affinity(sid)
        threshold = (.96 + policy.energy_guard + policy.trust_inertia
                     - min(0., shift) - affinity)
        candidates.append((max(.25, threshold), -affinity, sid))
    threshold, _, sid = min(candidates, default=(float('inf'), 0., None))
    return threshold, sid


@dataclass(frozen=True, slots=True)
class Initiative:
    signature: tuple
    risk: float
    baseline: Baseline
    action: str = 'initiate'
    effort_cost: float = COST


def answer_return(speaker, signal, risk, friction, profile, trust_before):
    """Evaluate the reply like engagement using V19's gross return."""
    if signal is None:
        return -COST
    base = Baseline(1., trust_before, 0., 0.)
    trace = Initiative(speaker.last_signal or signal, speaker.last_risk, base)
    return dialogue_return(trace, signal, risk, speaker.trust, friction, profile, 1.) - COST

"""Deterministic Mind-to-Speech latent thought vector for Mara V27.

Zero external dependencies: uses only stdlib and the active libmara/py Backend.
"""
from dataclasses import dataclass
import math

from .frames import ACTIONS

D_THOUGHT = 64
ENERGY_BANDS = ("low", "mid", "high")
STRESS_BANDS = ("calm", "strained", "overload")
SURPRISE_BANDS = ("low", "mid", "high")
CONTRADICTIONS = ("none", "mild", "sharp")
ASSOC_BANDS = ("negative", "neutral", "positive")
RHYTHMS = ("short", "pause", "question")
REASONS = ("", "conflict", "force", "pressure")
ENERGY_MAX_TOKENS = {"low": 16, "mid": 32, "high": 56}


@dataclass(frozen=True, slots=True)
class ThoughtPacket:
    vector: tuple[float, ...]
    action: str
    energy_band: str
    max_tokens: int
    salient_token: str | None
    anchors: tuple[str, ...]
    reason: str


def _clamp(x, lo=-1.0, hi=1.0):
    if not math.isfinite(x):
        return 0.0
    return max(lo, min(hi, float(x)))


def _one_hot(out, offset, choices, value):
    if value in choices:
        out[offset + choices.index(value)] = 1.0


def build_thought_vector(core, sid, plan):
    """Encode SocialCore's detached SpeechPlan + live state into a 64-dim F32 tensor."""
    vals = [0.0] * D_THOUGHT
    _one_hot(vals, 0, ACTIONS, plan.action)
    _one_hot(vals, 5, ENERGY_BANDS, plan.energy_band)
    vals[8] = _clamp(core.energy, 0.0, 1.0)
    speaker = core.memory.speakers.get(sid)
    trust = (
        speaker.contact
        if (speaker is not None and speaker.contact is not None)
        else speaker.trust
        if speaker is not None
        else 0.5
    )
    vals[9] = _clamp(trust, 0.0, 1.0)
    _one_hot(vals, 10, STRESS_BANDS, core.self_regulation.stress)
    _one_hot(vals, 13, SURPRISE_BANDS, plan.surprise_band)
    _one_hot(vals, 16, CONTRADICTIONS, plan.contradiction)
    _one_hot(vals, 19, ASSOC_BANDS, plan.assoc_band)
    vals[22] = _clamp(core.field.assoc_score)
    vals[23] = _clamp(core.field.token_cosine)
    _one_hot(vals, 24, RHYTHMS, plan.rhythm)
    _one_hot(vals, 27, REASONS, plan.reason)
    vals[31] = _clamp(core.field.prev_delta or 0.0)

    theme = [0.0] * 32
    tok_vec = core.field.token_vector
    if tok_vec is not None and any(tok_vec.data):
        for i, v in enumerate(tok_vec.data):
            theme[i % 32] += float(v)
        norm = math.sqrt(sum(x * x for x in theme))
        if norm >= 1e-8:
            theme = [x / norm for x in theme]
        else:
            theme = [0.0] * 32
    elif plan.salient_token:
        proj = core.backend.token_project_form(plan.salient_token, 32, core.field.seed)
        theme = [float(x) for x in proj.data]
    vals[32:64] = theme
    return core.backend.tensor((D_THOUGHT,), vals, dtype="F32")


def build_thought_packet(core, sid, plan) -> ThoughtPacket:
    vec = build_thought_vector(core, sid, plan)
    return ThoughtPacket(
        vector=tuple(float(x) for x in vec.data),
        action=plan.action,
        energy_band=plan.energy_band,
        max_tokens=ENERGY_MAX_TOKENS[plan.energy_band],
        salient_token=plan.salient_token,
        anchors=tuple(plan.anchors),
        reason=plan.reason,
    )

"""Neural Wernicke perception contract for Mara V30.

Zero external dependencies: uses only stdlib and mara's bounded token helpers.
"""
from dataclasses import dataclass
import math

from .frames import phrases
from .lexicon import tokenize

D_PERCEPTION = 32
PERCEPTION_LABELS = (
    "coercion",
    "pressure",
    "contradiction",
    "warmth",
    "friction",
    "surprise",
)


def _clamp01(x: float) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        return 0.0
    return max(0.0, min(1.0, fx))


def _norm_vec(vec, width=D_PERCEPTION) -> tuple[float, ...]:
    vals = [0.0] * width
    if vec is not None:
        for i, v in enumerate(vec):
            fv = float(v)
            if math.isfinite(fv):
                vals[i % width] += fv
    norm = math.sqrt(sum(x * x for x in vals))
    if norm < 1e-8:
        return (0.0,) * width
    return tuple(x / norm for x in vals)


def _dot(a, b) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


@dataclass(frozen=True, slots=True)
class PerceivedThought:
    coercion: float
    pressure: float
    contradiction: float
    warmth: float
    friction: float
    surprise: float
    semantic_vec: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "coercion", _clamp01(self.coercion))
        object.__setattr__(self, "pressure", _clamp01(self.pressure))
        object.__setattr__(self, "contradiction", _clamp01(self.contradiction))
        object.__setattr__(self, "warmth", _clamp01(self.warmth))
        object.__setattr__(self, "friction", _clamp01(self.friction))
        object.__setattr__(self, "surprise", _clamp01(self.surprise))
        object.__setattr__(self, "semantic_vec", _norm_vec(self.semantic_vec, D_PERCEPTION))


def perception_to_features(perceived: PerceivedThought, raw_text: str = "", *, prev_vec=None) -> dict:
    """Translate LLM-perceived continuous thought into SocialCore ObservationInput features."""
    sim = _dot(perceived.semantic_vec, prev_vec) if (prev_vec is not None and len(prev_vec) == D_PERCEPTION) else None
    surprise_band = "high" if perceived.surprise >= 0.65 else "mid" if perceived.surprise >= 0.35 else "low"
    contradiction = "sharp" if perceived.contradiction >= 0.65 else "mild" if perceived.contradiction >= 0.35 else "none"
    if sim is None:
        repetition = "low"
    else:
        repetition = "high" if sim >= 0.90 else "mid" if sim >= 0.72 else "low"
    volatility = (
        "shifting"
        if ((sim is not None and sim < 0.25) or perceived.surprise >= 0.65 or perceived.friction >= 0.60)
        else "steady"
    )
    feats = {
        "surprise_band": surprise_band,
        "contradiction": contradiction,
        "repetition": repetition,
        "volatility": volatility,
        "neural_perception": True,
        "p_coercion": round(perceived.coercion, 4),
        "p_pressure": round(perceived.pressure, 4),
        "p_contradiction": round(perceived.contradiction, 4),
        "p_warmth": round(perceived.warmth, 4),
        "p_friction": round(perceived.friction, 4),
        "p_surprise": round(perceived.surprise, 4),
        "perception_vec": perceived.semantic_vec,
    }
    if raw_text:
        feats["tokens"] = tokenize(raw_text)
        feats["language"] = phrases(raw_text)
    return feats

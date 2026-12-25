"""Wire contracts. No normalization of arbitrary user text."""
from dataclasses import dataclass, asdict, field
from typing import Any, Literal
from math import isfinite
from .signals import ChannelState


def unit(v):
    if type(v) not in (int, float) or not 0 <= v <= 1 or not isfinite(v):
        raise ValueError('expected a finite number in [0,1]')


def identity(s):
    if type(s) is not str or not s.strip() or len(s)>128:
        raise ValueError('invalid speaker_id')


@dataclass(frozen=True, slots=True)
class ObservationInput:
    speaker_id: str
    channel: Literal['query','feedback','passive'] = 'query'
    action_token: str | None = None
    features: dict[str, Any] = field(default_factory=dict)
    benefit: float | None = None
    harm: float | None = None

    def __post_init__(self):
        identity(self.speaker_id)
        if self.channel not in ('query','feedback','passive'):
            raise ValueError('invalid channel')
        if self.channel=='feedback':
            if type(self.action_token) is not str or not self.action_token.strip():
                raise ValueError('missing action_token')
        elif self.action_token is not None:
            raise ValueError('non-feedback requires null action_token')
        if type(self.features) not in (dict, ChannelState) or not all(type(k) is str for k in self.features):
            raise ValueError('expected a feature object')
        if self.channel != 'feedback' and self.benefit is None and self.harm is None:
            return
        if self.channel == 'query':
            raise ValueError('query cannot contain outcomes')
        unit(self.benefit)
        unit(self.harm)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BrocaImpulse:
    allow_speech: bool
    mode: Literal['ACT','PROBE','SILENCE','QUARANTINE']
    intent: Literal['reply','refuse','unknown','pushback','brush_off','probe','none']
    reason_nodes: list[str]
    counterfactuals: list[str]
    tone: Literal['neutral','calm_firm','cold','snappy','dismissive']
    trust_level: float
    delta_reason: str = 'neutral'
    prev_delta: float | None = None

    def __post_init__(self):
        valid = {'ACT':('reply','refuse','unknown','pushback','brush_off'), 'PROBE':('probe',),
                 'SILENCE':('none',), 'QUARANTINE':('none',)}
        if self.intent not in valid.get(self.mode,()):
            raise ValueError('invalid mode/intent')
        if self.allow_speech is not (self.intent!='none'):
            raise ValueError('invalid speech gate')
        if self.tone not in ('neutral','calm_firm','cold','snappy','dismissive'):
            raise ValueError('invalid tone')
        for nodes in (self.reason_nodes,self.counterfactuals):
            if type(nodes) is not list or not all(type(n) is str for n in nodes):
                raise ValueError('expected a list of strings')
        unit(self.trust_level)
        if self.delta_reason not in ('neutral', 'payoff', 'drain', 'load_drop', 'boundary_fail'):
            raise ValueError('invalid outcome reason')
        if self.prev_delta is not None and (type(self.prev_delta) not in (int, float)
                                            or not isfinite(self.prev_delta)):
            raise ValueError('invalid previous delta')

    def to_dict(self):
        return asdict(self)


DOMAINS = ('anomalies', 'structure', 'novelty', 'noise')


@dataclass(frozen=True, slots=True)
class SelfReport:
    dominant_domains: tuple[str, ...]
    rejected_domains: tuple[str, ...]
    active_count: int
    plastic_count: int
    pruned_count: int
    # Immutable (domain, active involvement, active disengagement) rows.
    scores: tuple[tuple[str, float, float], ...] = ()
    engaged_profile: tuple[tuple[str, ...], ...] = ()
    dropped_profile: tuple[tuple[str, ...], ...] = ()
    selectivity_ratio: float = 0.
    avg_energy: float = 1.
    encounters: int = 0
    assoc_count: int = 0
    assoc_capacity: int = 500
    negative_tokens: tuple[str, ...] = ()
    positive_tokens: tuple[str, ...] = ()
    dominant_habit: str = 'dry'
    plastic_limit: int = 1000


@dataclass(frozen=True, slots=True)
class SpeechPlan:
    action: str
    energy_band: str
    surprise_band: str = 'low'
    contradiction: str = 'none'
    assoc_band: str = 'neutral'
    salient_token: str | None = None
    habit_weights: tuple[tuple[str, float, float, int], ...] = ()
    recent_replies: tuple[str, ...] = ()
    opener: str = 'dry'
    rhythm: str = 'short'
    reason: str = ''
    variant: int = 0
    anchors: tuple[str, ...] = ()
    frame: 'FrameChoice | None' = None


@dataclass(frozen=True, slots=True)
class FrameChoice:
    frame_id: str
    pattern: tuple[str, ...]
    punct: str
    tokens: tuple[str, ...] = ()

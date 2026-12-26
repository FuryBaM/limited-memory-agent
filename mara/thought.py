"""Deterministic Mind-to-Speech latent thought signals for Mara V27/V28.

Zero external dependencies: uses only stdlib and the active libmara/py Backend.
"""
from dataclasses import dataclass
from hashlib import blake2b
import math

from .frames import ACTIONS

D_THOUGHT = 64
D_BRAIN_TOKEN = 48
MAX_BRAIN_TOKENS = 9  # 1 state + 4 synaptic_input + 2 synaptic_hot + 2 policy_memory
MAX_ASSOC_TOKENS = 2
MAX_V31_TOKENS = MAX_BRAIN_TOKENS + MAX_ASSOC_TOKENS
BRAIN_TYPE_STATE = 0
BRAIN_TYPE_SYN_INPUT = 1
BRAIN_TYPE_SYN_HOT = 2
BRAIN_TYPE_POLICY = 3
BRAIN_TYPE_ASSOC = 4
N_BRAIN_TYPES = 5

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


@dataclass(frozen=True, slots=True)
class BrainThoughtPacket:
    tokens: tuple[tuple[float, ...], ...]
    token_types: tuple[int, ...]
    token_mask: tuple[int, ...]
    n_think_steps: int
    action: str
    energy_band: str
    max_tokens: int
    salient_token: str | None
    anchors: tuple[str, ...]
    reason: str
    vector: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class DriveThoughtPacket:
    tokens: tuple[tuple[float, ...], ...]
    token_types: tuple[int, ...]
    token_mask: tuple[int, ...]
    n_think_steps: int
    max_tokens: int
    energy: float
    trust: float
    boundary_drive: float
    approach_drive: float
    initiative_drive: float
    assoc_tokens: tuple[tuple[float, ...], ...] = ()
    assoc_mask: tuple[int, ...] = ()
    assoc_resonance: float = 0.0
    assoc_valence: float = 0.0

    def all_tokens(self):
        return (
            self.tokens + self.assoc_tokens,
            self.token_types + (BRAIN_TYPE_ASSOC,) * len(self.assoc_tokens),
            self.token_mask + self.assoc_mask,
        )


def _clamp(x, lo=-1.0, hi=1.0):
    if not math.isfinite(x):
        return 0.0
    return max(lo, min(hi, float(x)))


def _one_hot(out, offset, choices, value):
    if value in choices:
        out[offset + choices.index(value)] = 1.0


def _fold_norm(values, width):
    out = [0.0] * width
    for i, v in enumerate(values):
        fv = float(v)
        if math.isfinite(fv):
            out[i % width] += fv
    norm = math.sqrt(sum(x * x for x in out))
    if norm < 1e-8:
        return [0.0] * width
    return [x / norm for x in out]


def _fold_clamped(values, width):
    out = [0.0] * width
    for i, v in enumerate(values):
        fv = float(v)
        if math.isfinite(fv):
            out[i % width] += fv
    return [_clamp(x, -1.0, 1.0) for x in out]


def _hash_proj(key_str, width, seed):
    out = [0.0] * width
    digest_bytes = blake2b(f"{seed}:{key_str}".encode("utf-8"), digest_size=32).digest()
    for i in range(width):
        b = digest_bytes[i % len(digest_bytes)]
        sign = 1.0 if ((b >> (i % 8)) & 1) else -1.0
        # Add deterministic multi-byte mixing so width=32 gets distinct coordinates.
        code = int.from_bytes(
            blake2b(f"{seed}:{i}:{key_str}".encode("utf-8"), digest_size=4).digest(),
            "little",
        )
        out[(code >> 1) % width] += sign if (code & 1) else -sign
    norm = math.sqrt(sum(x * x for x in out))
    if norm < 1e-8:
        return [0.0] * width
    return [x / norm for x in out]


def _encode_state_prefix(core, sid, plan):
    vals = [0.0] * 32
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
    return vals


def build_thought_vector(core, sid, plan):
    """Encode SocialCore's detached SpeechPlan + live state into a 64-dim F32 tensor."""
    vals = _encode_state_prefix(core, sid, plan) + [0.0] * 32

    theme = [0.0] * 32
    tok_vec = core.field.token_vector
    if tok_vec is not None and any(tok_vec.data):
        theme = _fold_norm(tok_vec.data, 32)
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


def _state_brain_token(core, sid, plan) -> tuple[float, ...]:
    vals = _encode_state_prefix(core, sid, plan)
    speaker = core.memory.speakers.get(sid)
    harm = speaker.harm if speaker is not None else 0.0
    benefit = speaker.benefit if speaker is not None else 0.5
    surprise = speaker.surprise if speaker is not None else 0.0
    fast_error = speaker.fast_error if speaker is not None else 0.0
    archive_error = speaker.archive_error if speaker is not None else 0.0
    last_risk = speaker.last_risk if speaker is not None else 0.0
    turns = speaker.turns if speaker is not None else 0
    cold = float(speaker.cold) if speaker is not None else 0.0
    extra = [
        _clamp(harm, 0.0, 1.0),
        _clamp(benefit, 0.0, 1.0),
        _clamp(surprise, 0.0, 1.0),
        _clamp(fast_error, 0.0, 1.0),
        _clamp(archive_error, 0.0, 1.0),
        _clamp(last_risk, 0.0, 1.0),
        math.tanh(float(turns) / 10.0),
        cold,
        _clamp(core.reconfig_cost, 0.0, 1.0),
        _clamp(len(core.field.active) / max(1, core.field.active_limit), 0.0, 1.0),
        _clamp(len(core.field.plastic) / max(1, core.field.capacity), 0.0, 1.0),
        _clamp(len(core.synaptic.slots) / max(1, core.synaptic.capacity), 0.0, 1.0),
        math.tanh(float(core.self_regulation.streak) / 5.0),
        1.0 if plan.salient_token else 0.0,
        min(1.0, len(plan.anchors) / 2.0),
        1.0,
    ]
    return tuple(vals + extra)


def _synaptic_brain_token(layer, slot_idx, role_flag) -> tuple[float, ...]:
    d = layer.d_core
    p = layer.d_plast
    core_row = layer.core[slot_idx * d : (slot_idx + 1) * d]
    plast_row = layer.plastic.data[slot_idx * p : (slot_idx + 1) * p]
    gain = float(layer.gain.data[slot_idx])
    heat = float(layer.heat.data[slot_idx])
    obs = int(layer.obs.data[slot_idx])
    plast_norm = math.hypot(*plast_row) if plast_row else 0.0
    plast0 = float(plast_row[0]) if plast_row else 0.0
    stats = [
        _clamp(gain / 2.5, 0.0, 1.0),
        math.tanh(max(0.0, heat) / 5.0),
        math.tanh(max(0, obs) / 10.0),
        _clamp(plast_norm, 0.0, 1.0),
        _clamp(plast0, -1.0, 1.0),
        float(role_flag),
        1.0,
        0.0,
    ]
    return tuple(_fold_norm(core_row, 32) + _fold_clamped(plast_row, 8) + stats)


def _policy_memory_tokens(core, sid, max_k=2) -> list[tuple[float, ...]]:
    out = []
    speaker = core.memory.speakers.get(sid)
    trace = speaker.pending_turn if speaker is not None else None
    policy_items = []
    if trace is not None:
        seen = set()
        for key in trace.keys:
            if key in seen:
                continue
            seen.add(key)
            param = core.field._get(key)
            if param is not None:
                score = float(param.heat) * (abs(float(param.weight)) + 0.1)
                policy_items.append((score, repr(key), key, param))
        policy_items.sort(key=lambda item: (-item[0], item[1]))
    for _, key_repr, _, param in policy_items:
        if len(out) >= max_k:
            return out
        stats = [
            _clamp(param.weight, -1.0, 1.0),
            math.tanh(max(0.0, float(param.heat)) / 5.0),
            math.tanh(max(0, int(param.age)) / 24.0),
            math.tanh(max(0, int(param.observations)) / 10.0),
            1.0 if param.zone == "active" else 0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
        out.append(tuple(stats + _hash_proj(key_repr, 32, core.field.seed)))

    mem_items = []
    for is_archive, table in ((1.0, core.memory.archive), (0.0, core.memory.fast)):
        for k, cell in table.items():
            if k[0] != sid:
                continue
            mem_items.append((float(cell.heat), is_archive, repr(k[1]), cell))
    mem_items.sort(key=lambda item: (-item[0], -item[1], item[2]))
    for _, is_archive, key_repr, cell in mem_items:
        if len(out) >= max_k:
            return out
        stats = [
            0.0,
            math.tanh(max(0.0, float(cell.heat)) / 5.0),
            math.tanh(max(0, core.memory.clock - int(cell.last)) / 24.0),
            math.tanh(max(0, int(cell.n)) / 10.0),
            is_archive,
            _clamp(cell.benefit, 0.0, 1.0),
            _clamp(cell.harm, 0.0, 1.0),
            _clamp(cell.surprise, 0.0, 1.0),
            is_archive,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
        out.append(tuple(stats + _hash_proj(key_repr, 32, core.field.seed)))
    return out


def _compute_think_steps(plan) -> int:
    if plan.energy_band == "low":
        return 1
    hard = plan.contradiction == "sharp" or plan.surprise_band == "high"
    if plan.energy_band == "mid":
        return 3 if hard else 2
    return 4 if hard else 3


def build_brain_thought_packet(core, sid, plan) -> BrainThoughtPacket:
    """Emit a fixed-shape sequence of typed live brain-activity tokens from SocialCore."""
    zeros = (0.0,) * D_BRAIN_TOKEN
    tokens = [_state_brain_token(core, sid, plan)]
    types = [BRAIN_TYPE_STATE]
    mask = [1]

    layer = core.synaptic
    speaker = core.memory.speakers.get(sid)
    trace = speaker.pending_turn if speaker is not None else None
    raw_inputs = (
        trace.tokens
        if (trace is not None and trace.tokens)
        else tuple(t for t in (plan.salient_token, *plan.anchors) if t)
    )
    input_slots = []
    seen_slots = set()
    p = layer.d_plast
    for tok in raw_inputs:
        idx = layer.slots.get(tok)
        if idx is None or idx in seen_slots:
            continue
        seen_slots.add(idx)
        plast_row = layer.plastic.data[idx * p : (idx + 1) * p]
        score = float(layer.gain.data[idx]) * (1.0 + math.hypot(*plast_row))
        input_slots.append((score, tok, idx))
    input_slots.sort(key=lambda item: (-item[0], item[1]))
    chosen_inputs = input_slots[:4]
    for _, _, idx in chosen_inputs:
        tokens.append(_synaptic_brain_token(layer, idx, 1.0))
        types.append(BRAIN_TYPE_SYN_INPUT)
        mask.append(1)
    while len(tokens) < 5:
        tokens.append(zeros)
        types.append(BRAIN_TYPE_SYN_INPUT)
        mask.append(0)

    input_idx_set = seen_slots
    hot_slots = []
    for tok, idx in layer.slots.items():
        if idx in input_idx_set:
            continue
        score = float(layer.heat.data[idx]) * float(layer.gain.data[idx])
        hot_slots.append((score, tok, idx))
    hot_slots.sort(key=lambda item: (-item[0], item[1]))
    for _, _, idx in hot_slots[:2]:
        tokens.append(_synaptic_brain_token(layer, idx, 0.0))
        types.append(BRAIN_TYPE_SYN_HOT)
        mask.append(1)
    while len(tokens) < 7:
        tokens.append(zeros)
        types.append(BRAIN_TYPE_SYN_HOT)
        mask.append(0)

    for ptok in _policy_memory_tokens(core, sid, max_k=2):
        tokens.append(ptok)
        types.append(BRAIN_TYPE_POLICY)
        mask.append(1)
    while len(tokens) < MAX_BRAIN_TOKENS:
        tokens.append(zeros)
        types.append(BRAIN_TYPE_POLICY)
        mask.append(0)

    vec = build_thought_packet(core, sid, plan).vector
    return BrainThoughtPacket(
        tokens=tuple(tokens),
        token_types=tuple(types),
        token_mask=tuple(mask),
        n_think_steps=_compute_think_steps(plan),
        action=plan.action,
        energy_band=plan.energy_band,
        max_tokens=ENERGY_MAX_TOKENS[plan.energy_band],
        salient_token=plan.salient_token,
        anchors=tuple(plan.anchors),
        reason=plan.reason,
        vector=vec,
    )


def _continuous_max_tokens(energy: float) -> int:
    return int(round(28.0 + 84.0 * _clamp(energy, 0.0, 1.0)))


def _drive_state_token(core, sid, decision=None, *, initiative=False):
    speaker = core.memory.speakers.get(sid)
    energy = _clamp(core.energy, 0.0, 1.0)
    fatigue = 1.0 - energy
    trust = _clamp(
        speaker.contact
        if (speaker is not None and speaker.contact is not None)
        else speaker.trust
        if speaker is not None
        else 0.5,
        0.0,
        1.0,
    )
    harm = _clamp(speaker.harm, 0.0, 1.0) if speaker is not None else 0.0
    benefit = _clamp(speaker.benefit, 0.0, 1.0) if speaker is not None else 0.5
    last_risk = _clamp(speaker.last_risk, 0.0, 1.0) if speaker is not None else 0.0
    sp_surprise = _clamp(speaker.surprise, 0.0, 1.0) if speaker is not None else 0.0
    fast_error = _clamp(speaker.fast_error, 0.0, 1.0) if speaker is not None else 0.0
    archive_error = _clamp(speaker.archive_error, 0.0, 1.0) if speaker is not None else 0.0
    turns = speaker.turns if speaker is not None else 0
    cold = float(speaker.cold) if speaker is not None else 0.0

    signal = speaker.last_signal if speaker is not None else None
    if isinstance(signal, tuple) and len(signal) >= 4:
        surprise_level = {"low": 0.0, "mid": 0.5, "high": 1.0}.get(signal[0], 0.0)
        contradiction_level = {"none": 0.0, "mild": 0.5, "sharp": 1.0}.get(signal[1], 0.0)
        repetition_level = {"low": 0.0, "mid": 0.5, "high": 1.0}.get(signal[2], 0.0)
        volatility_level = 1.0 if signal[3] == "shifting" else 0.0
    else:
        surprise_level = contradiction_level = repetition_level = volatility_level = 0.0

    reason_nodes = tuple(decision.reason_nodes) if (decision is not None and hasattr(decision, "reason_nodes")) else ()
    coercion_level = 1.0 if any("coercion" in str(n) for n in reason_nodes) else 0.0
    pressure_level = 1.0 if any("pressure" in str(n) for n in reason_nodes) else 0.5 * repetition_level
    if any(str(n) == "contradiction=1" for n in reason_nodes):
        contradiction_level = max(contradiction_level, 1.0)

    p_scores = getattr(core.field, "perception_scores", None)
    p_warmth = 0.0
    p_friction = 0.0
    if isinstance(p_scores, dict):
        coercion_level = max(coercion_level, _clamp(p_scores.get("p_coercion", 0.0), 0.0, 1.0))
        pressure_level = max(pressure_level, _clamp(p_scores.get("p_pressure", 0.0), 0.0, 1.0))
        contradiction_level = max(contradiction_level, _clamp(p_scores.get("p_contradiction", 0.0), 0.0, 1.0))
        surprise_level = max(surprise_level, _clamp(p_scores.get("p_surprise", 0.0), 0.0, 1.0))
        p_warmth = _clamp(p_scores.get("p_warmth", 0.0), 0.0, 1.0)
        p_friction = _clamp(p_scores.get("p_friction", 0.0), 0.0, 1.0)

    stress_level = math.tanh(float(core.self_regulation.streak) / 4.0)
    boundary_drive = _clamp(
        max(last_risk, harm, 1.0 - trust, 0.85 * coercion_level, 0.70 * pressure_level),
        0.0,
        1.0,
    )
    approach_drive = _clamp(
        (benefit - harm) + 0.6 * (trust - 0.5) - 0.8 * last_risk - 0.5 * coercion_level
        + 0.25 * p_warmth - 0.35 * p_friction,
        -1.0,
        1.0,
    )
    initiative_drive = 1.0 if initiative else _clamp(core.idle.pressure, 0.0, 1.0)

    controls = core.last_controls
    c_eg = _clamp(controls.energy_guard / 0.30, -1.0, 1.0)
    c_pr = _clamp(controls.plasticity_rate / 0.45, -1.0, 1.0)
    c_ss = _clamp(controls.stress_shift / 0.30, -1.0, 1.0)
    c_ti = _clamp(controls.trust_inertia / 0.30, -1.0, 1.0)

    active_ratio = _clamp(len(core.field.active) / max(1, core.field.active_limit), 0.0, 1.0)
    plastic_ratio = _clamp(len(core.field.plastic) / max(1, core.field.capacity), 0.0, 1.0)
    synaptic_ratio = _clamp(len(core.synaptic.slots) / max(1, core.synaptic.capacity), 0.0, 1.0)

    head = [
        energy,
        fatigue,
        trust,
        harm,
        benefit,
        last_risk,
        sp_surprise,
        fast_error,
        archive_error,
        stress_level,
        boundary_drive,
        approach_drive,
        contradiction_level,
        surprise_level,
        repetition_level,
        volatility_level,
        coercion_level,
        pressure_level,
        _clamp(core.field.assoc_score),
        _clamp(core.field.token_cosine),
        _clamp(core.field.prev_delta or 0.0),
        initiative_drive,
        c_eg,
        c_pr,
        c_ss,
        c_ti,
        _clamp(core.reconfig_cost, 0.0, 1.0),
        math.tanh(float(turns) / 10.0),
        cold,
        active_ratio,
        plastic_ratio,
        synaptic_ratio,
    ]
    tok_vec = core.field.token_vector
    p_vec = getattr(core.field, "perception_vec", None)
    has_tok = tok_vec is not None and any(tok_vec.data)
    has_p = p_vec is not None and any(p_vec)
    if has_p and has_tok:
        pf = _fold_norm(p_vec, 16)
        tf = _fold_norm(tok_vec.data, 16)
        gist = _fold_norm([0.65 * a + 0.35 * b for a, b in zip(pf, tf)], 16)
    elif has_p:
        gist = _fold_norm(p_vec, 16)
    elif has_tok:
        gist = _fold_norm(tok_vec.data, 16)
    else:
        gist = [0.0] * 16
    summary = {
        "energy": energy,
        "trust": trust,
        "boundary_drive": boundary_drive,
        "approach_drive": approach_drive,
        "initiative_drive": initiative_drive,
        "contradiction_level": contradiction_level,
        "surprise_level": surprise_level,
    }
    return tuple(head + gist), summary


def _compute_drive_think_steps(
    energy: float, contradiction_level: float, surprise_level: float, boundary_drive: float
) -> int:
    if energy < 0.30:
        return 1
    hard = contradiction_level >= 0.8 or surprise_level >= 0.8 or boundary_drive >= 0.7
    if energy < 0.70:
        return 3 if hard else 2
    return 4 if hard else 3


def _assoc_brain_token(sim: float, trace, resonance: float) -> tuple[float, ...]:
    cue_16 = _fold_norm(trace.cue, 16)
    imp_16 = _fold_norm(trace.imprint, 16)
    stats = [
        _clamp(trace.valence, -1.0, 1.0),
        _clamp(trace.trust_bias, 0.0, 1.0),
        _clamp(trace.energy_bias, 0.0, 1.0),
        _clamp(sim, 0.0, 1.0),
        math.tanh(max(0.0, float(trace.heat)) / 5.0),
        math.tanh(max(0, int(trace.obs)) / 10.0),
        _clamp(resonance, 0.0, 1.0),
        1.0,
    ] + [0.0] * 8
    return tuple(cue_16 + imp_16 + stats)


def build_drive_thought_packet(
    core, sid, decision=None, *, initiative=False
) -> DriveThoughtPacket:
    """Emit a label-free sequence of continuous live brain-activity tokens from SocialCore."""
    zeros = (0.0,) * D_BRAIN_TOKEN
    state_tok, info = _drive_state_token(core, sid, decision, initiative=initiative)
    tokens = [state_tok]
    types = [BRAIN_TYPE_STATE]
    mask = [1]

    layer = core.synaptic
    speaker = core.memory.speakers.get(sid)
    trace = speaker.pending_turn if speaker is not None else None
    raw_inputs = (
        trace.tokens
        if (trace is not None and trace.tokens)
        else (speaker.echo,)
        if (speaker is not None and speaker.echo)
        else ()
    )
    input_slots = []
    seen_slots = set()
    p = layer.d_plast
    for tok in raw_inputs:
        idx = layer.slots.get(tok)
        if idx is None or idx in seen_slots:
            continue
        seen_slots.add(idx)
        plast_row = layer.plastic.data[idx * p : (idx + 1) * p]
        score = float(layer.gain.data[idx]) * (1.0 + math.hypot(*plast_row))
        input_slots.append((score, tok, idx))
    input_slots.sort(key=lambda item: (-item[0], item[1]))
    for _, _, idx in input_slots[:4]:
        tokens.append(_synaptic_brain_token(layer, idx, 1.0))
        types.append(BRAIN_TYPE_SYN_INPUT)
        mask.append(1)
    while len(tokens) < 5:
        tokens.append(zeros)
        types.append(BRAIN_TYPE_SYN_INPUT)
        mask.append(0)

    hot_slots = []
    for tok, idx in layer.slots.items():
        if idx in seen_slots:
            continue
        score = float(layer.heat.data[idx]) * float(layer.gain.data[idx])
        hot_slots.append((score, tok, idx))
    hot_slots.sort(key=lambda item: (-item[0], item[1]))
    for _, _, idx in hot_slots[:2]:
        tokens.append(_synaptic_brain_token(layer, idx, 0.0))
        types.append(BRAIN_TYPE_SYN_HOT)
        mask.append(1)
    while len(tokens) < 7:
        tokens.append(zeros)
        types.append(BRAIN_TYPE_SYN_HOT)
        mask.append(0)

    for ptok in _policy_memory_tokens(core, sid, max_k=2):
        tokens.append(ptok)
        types.append(BRAIN_TYPE_POLICY)
        mask.append(1)
    while len(tokens) < MAX_BRAIN_TOKENS:
        tokens.append(zeros)
        types.append(BRAIN_TYPE_POLICY)
        mask.append(0)

    recall = getattr(core.field, "last_recall", None)
    assoc_tokens = []
    assoc_mask = []
    assoc_res = 0.0
    assoc_val = 0.0
    if recall is not None and recall.matches:
        assoc_res = _clamp(recall.resonance, 0.0, 1.0)
        assoc_val = _clamp(recall.valence, -1.0, 1.0)
        for sim, tr in recall.matches[:MAX_ASSOC_TOKENS]:
            assoc_tokens.append(_assoc_brain_token(sim, tr, assoc_res))
            assoc_mask.append(1)
    while len(assoc_tokens) < MAX_ASSOC_TOKENS:
        assoc_tokens.append(zeros)
        assoc_mask.append(0)

    approach_drive = _clamp(info["approach_drive"] + 0.15 * assoc_val * assoc_res, -1.0, 1.0)
    return DriveThoughtPacket(
        tokens=tuple(tokens),
        token_types=tuple(types),
        token_mask=tuple(mask),
        n_think_steps=_compute_drive_think_steps(
            info["energy"],
            info["contradiction_level"],
            info["surprise_level"],
            info["boundary_drive"],
        ),
        max_tokens=_continuous_max_tokens(info["energy"]),
        energy=info["energy"],
        trust=info["trust"],
        boundary_drive=info["boundary_drive"],
        approach_drive=approach_drive,
        initiative_drive=info["initiative_drive"],
        assoc_tokens=tuple(assoc_tokens),
        assoc_mask=tuple(assoc_mask),
        assoc_resonance=assoc_res,
        assoc_valence=assoc_val,
    )

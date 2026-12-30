"""V34 Metabolic Plasticity: energy expenditure driven by online weight change |ΔW| and |W|.

Pure Python stdlib, zero external dependencies.
Emergent effects without hardcoded rules:
- Familiar speakers and predictable contexts produce smaller |ΔW|, lowering energy burn.
- Novelty, contradiction, and emotional whiplash drive larger |ΔW|, causing faster fatigue.
- Active weight norm |W| adds a gentle basal metabolic maintenance cost.
"""
from dataclasses import dataclass, replace
import math

from .contracts import identity
from .field import EFFORT

VERSION = 34


def _finite(x: float, default: float = 0.0) -> float:
    fx = float(x)
    return fx if math.isfinite(fx) else default


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, _finite(x, lo)))


@dataclass(frozen=True, slots=True)
class MetabolicConfig:
    enabled: bool = False
    base_effort_floor: float = 0.35
    delta_w_scale: float = 0.11
    weight_norm_scale: float = 0.012
    familiarity_ema: float = 0.25
    max_extra_cost: float = 0.22

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('enabled must be bool')
        if not (0.0 <= _finite(self.base_effort_floor, -1.0) <= 1.0):
            raise ValueError('base_effort_floor must be in [0, 1]')
        if _finite(self.delta_w_scale, -1.0) < 0.0:
            raise ValueError('delta_w_scale must be non-negative')
        if _finite(self.weight_norm_scale, -1.0) < 0.0:
            raise ValueError('weight_norm_scale must be non-negative')
        if not (0.0 < _finite(self.familiarity_ema, -1.0) <= 1.0):
            raise ValueError('familiarity_ema must be in (0, 1]')
        if _finite(self.max_extra_cost, -1.0) < 0.0:
            raise ValueError('max_extra_cost must be non-negative')


@dataclass(frozen=True, slots=True)
class MetabolicReport:
    enabled: bool = False
    delta_w: float = 0.0
    dw_field: float = 0.0
    dw_assoc: float = 0.0
    dw_syn: float = 0.0
    weight_norm: float = 0.0
    familiarity: float = 0.0
    action_cost: float = 0.0
    plastic_burn: float = 0.0
    maint_burn: float = 0.0
    total_cost: float = 0.0
    cumulative_delta_w: float = 0.0
    dw_language: float = 0.0
    search_cost: float = 0.0


class MetabolicPlasticity:
    def __init__(self, config: MetabolicConfig | bool = False):
        if isinstance(config, MetabolicConfig):
            self.config = config
        elif type(config) is bool:
            self.config = MetabolicConfig(enabled=config)
        else:
            raise TypeError('expected bool or MetabolicConfig')
        self.speaker_familiarity: dict[str, float] = {}
        self.cumulative_delta_w: float = 0.0
        self.last = MetabolicReport(enabled=self.config.enabled)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def set_enabled(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError('enabled must be bool')
        self.config = replace(self.config, enabled=enabled)
        self.last = replace(self.last, enabled=enabled)

    def familiarity(self, sid: str) -> float:
        return self.speaker_familiarity.get(sid, 0.0)

    def effort_scale(self, sid: str, familiarity=None) -> float:
        if not self.enabled:
            return 1.0
        floor = self.config.base_effort_floor
        fam = self.familiarity(sid) if familiarity is None else familiarity
        return floor + (1.0 - floor) * (1.0 - fam)

    def observe(
        self,
        sid: str,
        action: str,
        *,
        dw_field: float = 0.0,
        dw_assoc: float = 0.0,
        dw_syn: float = 0.0,
        dw_language: float = 0.0,
        search_cost: float = 0.0,
        w_field: float = 0.0,
        w_assoc: float = 0.0,
        w_syn: float = 0.0,
        resonance: float = 0.0,
        frozen: bool = False,
        familiarity: float | None = None,
    ) -> MetabolicReport:
        dw_f = max(0.0, _finite(dw_field))
        dw_a = max(0.0, _finite(dw_assoc))
        dw_s = max(0.0, _finite(dw_syn))
        dw_l = 0.0 if frozen else max(0.0, _finite(dw_language))
        delta_w = 0.0 if frozen else (dw_f + 0.45 * dw_a + 0.50 * dw_s + dw_l)
        weight_norm = min(
            2.0,
            0.50 * max(0.0, _finite(w_field))
            + 0.25 * max(0.0, _finite(w_assoc))
            + 0.25 * max(0.0, _finite(w_syn)),
        )
        res = _clamp(resonance, 0.0, 1.0)
        inst_fam = 1.0 / (1.0 + 1.8 * delta_w)
        if res > 0.5:
            inst_fam += min(0.15, 0.15 * (res - 0.5))
        inst_fam = _clamp(inst_fam, 0.0, 1.0)

        if frozen:
            fam = self.familiarity(sid)
        else:
            ema = self.config.familiarity_ema
            prev = self.speaker_familiarity.get(sid, 0.0)
            fam = _clamp((1.0 - ema) * prev + ema * inst_fam, 0.0, 1.0)
            if familiarity is not None:
                fam = _clamp(familiarity, 0., 1.)
            self.speaker_familiarity[sid] = fam
            self.cumulative_delta_w += delta_w

        base = float(EFFORT.get(action, 0.0))
        if base == 0.0:
            action_cost = 0.0
            plastic_burn = min(self.config.max_extra_cost, self.config.delta_w_scale * dw_l)
            maint_burn = self.config.weight_norm_scale * weight_norm * 0.25
            total_cost = maint_burn + plastic_burn
        else:
            floor = self.config.base_effort_floor
            action_cost = base * (floor + (1.0 - floor) * (1.0 - fam))
            plastic_burn = min(self.config.max_extra_cost, self.config.delta_w_scale * delta_w)
            maint_burn = self.config.weight_norm_scale * weight_norm
            total_cost = action_cost + plastic_burn + maint_burn

        search_cost = max(0., _finite(search_cost))
        total_cost += search_cost
        report = MetabolicReport(
            search_cost=search_cost,
            enabled=self.enabled,
            delta_w=delta_w,
            dw_field=dw_f,
            dw_assoc=dw_a,
            dw_syn=dw_s,
            dw_language=dw_l,
            weight_norm=weight_norm,
            familiarity=fam,
            action_cost=action_cost,
            plastic_burn=plastic_burn,
            maint_burn=maint_burn,
            total_cost=total_cost,
            cumulative_delta_w=self.cumulative_delta_w,
        )
        self.last = report
        return report

    def on_new_session(self, sid: str, was_locked: bool) -> None:
        if was_locked and sid in self.speaker_familiarity:
            self.speaker_familiarity[sid] *= 0.5

    def tick_idle(self) -> None:
        self.last = MetabolicReport(enabled=self.enabled, cumulative_delta_w=self.cumulative_delta_w)

    def dump(self) -> dict:
        c = self.config
        return {
            'version': VERSION,
            'config': {
                'enabled': c.enabled,
                'base_effort_floor': float(c.base_effort_floor),
                'delta_w_scale': float(c.delta_w_scale),
                'weight_norm_scale': float(c.weight_norm_scale),
                'familiarity_ema': float(c.familiarity_ema),
                'max_extra_cost': float(c.max_extra_cost),
            },
            'speaker_familiarity': {
                sid: float(val) for sid, val in sorted(self.speaker_familiarity.items())
            },
            'cumulative_delta_w': float(self.cumulative_delta_w),
        }

    def restore(self, block: dict) -> None:
        def require(ok: bool):
            if not ok:
                raise ValueError('invalid metabolism checkpoint')

        require(type(block) is dict and block.get('version') == VERSION)
        require(set(block) == {'version', 'config', 'speaker_familiarity', 'cumulative_delta_w'})
        cfg_raw = block['config']
        expected_cfg = {
            'enabled',
            'base_effort_floor',
            'delta_w_scale',
            'weight_norm_scale',
            'familiarity_ema',
            'max_extra_cost',
        }
        require(type(cfg_raw) is dict and set(cfg_raw) == expected_cfg)
        for k in expected_cfg - {'enabled'}:
            require(type(cfg_raw[k]) in (int, float) and math.isfinite(cfg_raw[k]))
        cfg = MetabolicConfig(**cfg_raw)

        fam_raw = block['speaker_familiarity']
        require(type(fam_raw) is dict)
        fam_clean: dict[str, float] = {}
        for sid, val in fam_raw.items():
            identity(sid)
            require(type(val) in (int, float) and math.isfinite(val) and 0.0 <= val <= 1.0)
            fam_clean[sid] = float(val)

        cum = block['cumulative_delta_w']
        require(type(cum) in (int, float) and math.isfinite(cum) and cum >= 0.0)

        self.config = cfg
        self.speaker_familiarity = fam_clean
        self.cumulative_delta_w = float(cum)
        self.last = MetabolicReport(enabled=cfg.enabled, cumulative_delta_w=self.cumulative_delta_w)

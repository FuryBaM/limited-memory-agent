"""Bounded Hebbian/Hopfield vector associative memory layer for Mara V31.

Zero external dependencies: pure Python stdlib. Works identically on py and cpp backends.
Stores learned cue -> imprint associations with valence, trust/energy bias, heat decay,
and deterministic coldest eviction. Never touched by passive --read ingestion.
"""
from dataclasses import dataclass
import math
from .semantic import SemanticMemory

D_ASSOC = 32
DEFAULT_ASSOC_CAP = 256
MERGE_COSINE = 0.82


def _clamp(x: float, lo: float, hi: float) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        return 0.0
    return max(lo, min(hi, fx))


def _fold_norm(vec, width=D_ASSOC) -> tuple[float, ...]:
    vals = [0.0] * width
    if vec is None:
        return (0.0,) * width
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


@dataclass(slots=True)
class AssociativeTrace:
    cue: tuple[float, ...]
    imprint: tuple[float, ...]
    valence: float = 0.0
    trust_bias: float = 0.5
    energy_bias: float = 0.5
    heat: float = 1.0
    obs: int = 1


@dataclass(frozen=True, slots=True)
class AssociativeRecall:
    recalled_vec: tuple[float, ...]
    valence: float
    resonance: float
    matches: tuple[tuple[float, AssociativeTrace], ...]


class AssociativeMemoryLayer:
    def __init__(self, capacity=DEFAULT_ASSOC_CAP, d_assoc=D_ASSOC, *, frozen=False):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("invalid associative capacity")
        if type(d_assoc) is not int or d_assoc < 1:
            raise ValueError("invalid associative dimension")
        self.capacity = capacity
        self.semantic = SemanticMemory()
        self.d_assoc = d_assoc
        self.frozen = bool(frozen)
        self._traces: list[AssociativeTrace] = []
        self.last_delta_w: float = 0.0

    def __len__(self) -> int:
        return len(self._traces) + len(self.semantic.rows)

    def reserve_one(self):
        if len(self) >= self.capacity:
            cold = min(self._traces, key=lambda t: (t.heat, t.obs))
            self._traces.remove(cold)

    @property
    def traces(self) -> tuple[AssociativeTrace, ...]:
        return tuple(self._traces)

    def decay(self, gamma: float = 0.995) -> None:
        self.last_delta_w = 0.0
        g = _clamp(gamma, 0.0, 1.0)
        for tr in self._traces:
            tr.heat *= g

    def weight_norm_mean(self) -> float:
        if not self._traces:
            return 0.0
        return sum(abs(tr.valence) * min(1.0, tr.heat / 5.0) for tr in self._traces) / len(self._traces)

    def recall(self, cue_vec, top_k: int = 2) -> AssociativeRecall:
        zeros = (0.0,) * self.d_assoc
        cue = _fold_norm(cue_vec, self.d_assoc)
        if not self._traces or not any(cue):
            return AssociativeRecall(zeros, 0.0, 0.0, ())
        scored = []
        for tr in self._traces:
            sim = _dot(cue, tr.cue)
            if sim > 0.05:
                scored.append((sim, tr))
        if not scored:
            return AssociativeRecall(zeros, 0.0, 0.0, ())
        scored.sort(key=lambda item: (-item[0], -item[1].heat, -item[1].obs))
        acc = [0.0] * self.d_assoc
        w_sum = 0.0
        val_sum = 0.0
        for sim, tr in scored:
            w = math.exp(4.0 * sim) * math.log1p(max(0.0, tr.heat))
            if w <= 0.0:
                continue
            w_sum += w
            val_sum += w * tr.valence
            for i in range(self.d_assoc):
                acc[i] += w * tr.imprint[i]
        recalled = _fold_norm(acc, self.d_assoc) if w_sum > 0.0 else zeros
        valence = _clamp(val_sum / w_sum, -1.0, 1.0) if w_sum > 0.0 else 0.0
        resonance = _clamp(scored[0][0], 0.0, 1.0)
        return AssociativeRecall(recalled, valence, resonance, tuple(scored[: max(0, top_k)]))

    def bind(
        self,
        cue_vec,
        imprint_vec,
        delta: float,
        *,
        trust: float = 0.5,
        energy: float = 0.5,
        alpha: float = 0.25,
    ) -> bool:
        if self.frozen:
            return False
        cue = _fold_norm(cue_vec, self.d_assoc)
        if not any(cue):
            return False
        imp = _fold_norm(imprint_vec, self.d_assoc)
        if not any(imp):
            imp = cue
        d_val = _clamp(delta, -1.0, 1.0)
        t_val = _clamp(trust, 0.0, 1.0)
        e_val = _clamp(energy, 0.0, 1.0)
        a = _clamp(alpha, 0.01, 1.0)

        best_idx = -1
        best_sim = -2.0
        for idx, tr in enumerate(self._traces):
            sim = _dot(cue, tr.cue)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= MERGE_COSINE:
            tr = self._traces[best_idx]
            old_cue = tr.cue
            old_imp = tr.imprint
            old_val = tr.valence
            tr.cue = _fold_norm(
                [(1.0 - a) * tr.cue[i] + a * cue[i] for i in range(self.d_assoc)],
                self.d_assoc,
            )
            tr.imprint = _fold_norm(
                [(1.0 - a) * tr.imprint[i] + a * imp[i] for i in range(self.d_assoc)],
                self.d_assoc,
            )
            tr.valence = _clamp((1.0 - a) * tr.valence + a * d_val, -1.0, 1.0)
            tr.trust_bias = _clamp((1.0 - a) * tr.trust_bias + a * t_val, 0.0, 1.0)
            tr.energy_bias = _clamp((1.0 - a) * tr.energy_bias + a * e_val, 0.0, 1.0)
            tr.heat = min(1e6, tr.heat + 1.0 + abs(d_val))
            tr.obs += 1
            self.last_delta_w += (
                math.sqrt(sum((x - y) ** 2 for x, y in zip(old_cue, tr.cue)))
                + math.sqrt(sum((x - y) ** 2 for x, y in zip(old_imp, tr.imprint)))
                + abs(tr.valence - old_val)
            )
            return True

        new_trace = AssociativeTrace(
            cue=cue,
            imprint=imp,
            valence=d_val,
            trust_bias=t_val,
            energy_bias=e_val,
            heat=1.0 + abs(d_val),
            obs=1,
        )
        if len(self) >= self.capacity:
            victim = min(
                range(len(self._traces)),
                key=lambda i: (self._traces[i].heat, self._traces[i].obs, i),
            )
            self._traces[victim] = new_trace
        else:
            self._traces.append(new_trace)
        self.last_delta_w += 1.0 + abs(d_val)
        return True

    def resized(self, new_cap: int) -> "AssociativeMemoryLayer":
        if type(new_cap) is not int or new_cap < self.capacity:
            raise ValueError("associative resize only supports growth")
        out = type(self)(capacity=new_cap, d_assoc=self.d_assoc, frozen=self.frozen)
        # Preserve the bit representation of packed traces during growth.
        from copy import deepcopy
        out.semantic.rows = deepcopy(self.semantic.rows)
        out._traces = [
            AssociativeTrace(
                cue=tr.cue,
                imprint=tr.imprint,
                valence=tr.valence,
                trust_bias=tr.trust_bias,
                energy_bias=tr.energy_bias,
                heat=tr.heat,
                obs=tr.obs,
            )
            for tr in self._traces
        ]
        return out

    def dump(self) -> dict:
        return {
            **({"semantic_v35": self.semantic.dump()} if self.semantic.rows else {}),
            "version": 31,
            "capacity": self.capacity,
            "d_assoc": self.d_assoc,
            "frozen": self.frozen,
            "traces": [
                {
                    "cue": [round(float(x), 7) for x in tr.cue],
                    "imprint": [round(float(x), 7) for x in tr.imprint],
                    "valence": float(tr.valence),
                    "trust_bias": float(tr.trust_bias),
                    "energy_bias": float(tr.energy_bias),
                    "heat": float(tr.heat),
                    "obs": int(tr.obs),
                }
                for tr in self._traces
            ],
        }

    def restore(self, block: dict) -> None:
        if (
            type(block) is not dict
            or block.get("version") != 31
            or set(block) - {"semantic_v35"} != {"version", "capacity", "d_assoc", "frozen", "traces"}
        ):
            raise ValueError("invalid associative checkpoint")
        cap = block["capacity"]
        dim = block["d_assoc"]
        if type(cap) is not int or cap < 1 or cap > self.capacity:
            raise ValueError("invalid associative capacity in checkpoint")
        if type(dim) is not int or dim != self.d_assoc:
            raise ValueError("invalid associative dimension in checkpoint")
        if type(block["frozen"]) is not bool:
            raise ValueError("invalid associative frozen flag")
        raw_traces = block["traces"]
        if type(raw_traces) is not list or len(raw_traces) > self.capacity:
            raise ValueError("invalid associative traces list")
        expected_keys = {"cue", "imprint", "valence", "trust_bias", "energy_bias", "heat", "obs"}
        restored = []
        for row in raw_traces:
            if type(row) is not dict or set(row) != expected_keys:
                raise ValueError("invalid associative trace row")
            cue = row["cue"]
            imp = row["imprint"]
            if (
                type(cue) is not list
                or len(cue) != self.d_assoc
                or not all(type(x) in (int, float) and math.isfinite(x) for x in cue)
            ):
                raise ValueError("invalid associative cue")
            if (
                type(imp) is not list
                or len(imp) != self.d_assoc
                or not all(type(x) in (int, float) and math.isfinite(x) for x in imp)
            ):
                raise ValueError("invalid associative imprint")
            obs = row["obs"]
            if type(obs) is not int or obs < 1:
                raise ValueError("invalid associative obs")
            restored.append(
                AssociativeTrace(
                    cue=tuple(float(x) for x in cue),
                    imprint=tuple(float(x) for x in imp),
                    valence=_clamp(row["valence"], -1.0, 1.0),
                    trust_bias=_clamp(row["trust_bias"], 0.0, 1.0),
                    energy_bias=_clamp(row["energy_bias"], 0.0, 1.0),
                    heat=max(0.0, min(1e6, float(row["heat"]))),
                    obs=obs,
                )
            )
        self.semantic.restore(block.get("semantic_v35", []), min(cap // 2, cap - len(restored)))
        self.frozen = block["frozen"]
        self._traces = restored

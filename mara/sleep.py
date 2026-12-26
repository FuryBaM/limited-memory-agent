"""CLS Sleep Consolidation for Mara V33 (hippocampus -> speech cortex).

Pure stdlib for SleepEpisode, SleepReplayBuffer and SleepReport.
PyTorch is imported lazily ONLY inside sleep_consolidate().
"""
from dataclasses import dataclass
import math
import random


@dataclass(slots=True)
class SleepEpisode:
    user: str
    reply: str
    history: tuple
    tokens: tuple
    token_types: tuple
    token_mask: tuple
    n_think_steps: int
    prev_delta: float
    trust: float
    heat: float = 1.0


@dataclass(frozen=True, slots=True)
class SleepReport:
    ran: bool
    rolled_back: bool
    episodes_used: int
    steps: int
    val_loss_before: float | None
    val_loss_after: float | None
    reason: str


class SleepReplayBuffer:
    """Bounded daytime replay buffer with strict sleep-hygiene admission gate."""

    def __init__(self, capacity: int = 64):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("invalid sleep replay capacity")
        self.capacity = capacity
        self._episodes: list[SleepEpisode] = []

    def __len__(self) -> int:
        return len(self._episodes)

    def record(
        self,
        user: str,
        reply: str,
        packet,
        *,
        decision=None,
        prev_delta: float = 0.0,
        trust: float = 0.5,
        coercion: float = 0.0,
        pressure: float = 0.0,
        harm: float = 0.0,
        history=(),
    ) -> bool:
        reply_s = (reply or "").strip()
        if not reply_s:
            return False
        if decision is not None and (not decision.allow_speech or decision.mode == "QUARANTINE"):
            return False
        if not (
            math.isfinite(prev_delta)
            and math.isfinite(trust)
            and math.isfinite(coercion)
            and math.isfinite(pressure)
            and math.isfinite(harm)
        ):
            return False
        if prev_delta <= 0.0 or coercion >= 0.45 or pressure >= 0.45 or harm >= 0.35 or trust < 0.50:
            return False

        if hasattr(packet, "all_tokens"):
            toks, typs, msk = packet.all_tokens()
        else:
            toks, typs, msk = packet.tokens, packet.token_types, packet.token_mask

        ep = SleepEpisode(
            user=str(user or ""),
            reply=reply_s,
            history=tuple((str(u), str(m)) for u, m in tuple(history)[-2:]),
            tokens=tuple(tuple(float(x) for x in r) for r in toks),
            token_types=tuple(int(x) for x in typs),
            token_mask=tuple(int(x) for x in msk),
            n_think_steps=max(1, min(4, int(getattr(packet, "n_think_steps", 2)))),
            prev_delta=float(prev_delta),
            trust=float(trust),
            heat=1.0 + float(prev_delta) * 2.0,
        )
        if len(self._episodes) >= self.capacity:
            victim = min(
                range(len(self._episodes)),
                key=lambda i: (self._episodes[i].heat, self._episodes[i].prev_delta, i),
            )
            self._episodes[victim] = ep
        else:
            self._episodes.append(ep)
        return True

    def hot_episodes(self, limit: int = 16) -> list[SleepEpisode]:
        ordered = sorted(self._episodes, key=lambda ep: (-ep.heat, -ep.prev_delta))
        return ordered[: max(0, int(limit))]

    def clear(self) -> None:
        self._episodes.clear()

    def dump(self) -> dict:
        return {
            "version": 33,
            "capacity": self.capacity,
            "episodes": [
                {
                    "user": ep.user,
                    "reply": ep.reply,
                    "history": [list(p) for p in ep.history],
                    "tokens": [list(r) for r in ep.tokens],
                    "token_types": list(ep.token_types),
                    "token_mask": list(ep.token_mask),
                    "n_think_steps": ep.n_think_steps,
                    "prev_delta": ep.prev_delta,
                    "trust": ep.trust,
                    "heat": ep.heat,
                }
                for ep in self._episodes
            ],
        }

    def restore(self, block: dict) -> None:
        if type(block) is not dict or block.get("version") != 33:
            raise ValueError("invalid sleep replay checkpoint")
        raw = block.get("episodes")
        if type(raw) is not list or len(raw) > self.capacity:
            raise ValueError("invalid sleep replay episodes")
        restored = []
        for row in raw:
            restored.append(
                SleepEpisode(
                    user=str(row["user"]),
                    reply=str(row["reply"]),
                    history=tuple((str(u), str(m)) for u, m in row.get("history", ())),
                    tokens=tuple(tuple(float(x) for x in r) for r in row["tokens"]),
                    token_types=tuple(int(x) for x in row["token_types"]),
                    token_mask=tuple(int(x) for x in row["token_mask"]),
                    n_think_steps=int(row["n_think_steps"]),
                    prev_delta=float(row["prev_delta"]),
                    trust=float(row["trust"]),
                    heat=float(row.get("heat", 1.0)),
                )
            )
        self._episodes = restored


def _build_default_anchors(core, use_assoc: bool, seed: int = 42):
    from .adapter import StructuralInputAdapter
    from .contracts import ObservationInput
    from .core import SocialCore
    from .thought import build_drive_thought_packet
    from .thought_dataset import SCENARIOS

    adapter = StructuralInputAdapter()
    picked = [
        SCENARIOS[0],
        SCENARIOS[1],
        SCENARIOS[2],
        SCENARIOS[18],
        SCENARIOS[36],
        SCENARIOS[72],
        SCENARIOS[98],
        SCENARIOS[122],
        SCENARIOS[144],
        SCENARIOS[180],
        SCENARIOS[-2],
        SCENARIOS[-1],
    ]
    rows = []
    for _, energy, user_text, reply in picked:
        c = SocialCore(seed=seed)
        c.field.energy = energy
        d = c.process(ObservationInput("A", features=adapter.extract(user_text))) if user_text else None
        pkt = build_drive_thought_packet(c, "A", d)
        toks, typs, msk = pkt.all_tokens() if use_assoc else (pkt.tokens, pkt.token_types, pkt.token_mask)
        rows.append(
            SleepEpisode(
                user=user_text,
                reply=reply,
                history=(),
                tokens=toks,
                token_types=typs,
                token_mask=msk,
                n_think_steps=pkt.n_think_steps,
                prev_delta=0.25,
                trust=pkt.trust,
                heat=1.0,
            )
        )
    return rows


def sleep_consolidate(
    bridge,
    core,
    replay_buffer: SleepReplayBuffer,
    *,
    anchor_rows=None,
    steps: int = 3,
    lr: float = 4e-5,
    anchor_lambda: float = 0.05,
    max_val_increase: float = 0.05,
    batch_size: int = 2,
    seed: int = 42,
    force: bool = False,
) -> SleepReport:
    """Offline CLS micro-consolidation with L2 anchor, interleaved replay, and rollback."""
    if not force and core.self_regulation.stress != "calm":
        return SleepReport(False, False, 0, 0, None, None, "stress_not_calm")
    if len(replay_buffer) == 0:
        return SleepReport(False, False, 0, 0, None, None, "empty_buffer")

    import torch

    use_assoc = bool(getattr(bridge, "use_assoc", False))
    hot = replay_buffer.hot_episodes(limit=max(4, steps * batch_size))
    anchors = list(anchor_rows) if anchor_rows is not None else _build_default_anchors(core, use_assoc, seed=seed)
    split = max(2, len(anchors) // 3)
    anchor_val = anchors[:split]
    anchor_train = anchors[split:] or anchors

    before_state = bridge._adapter_state()
    trainable = [p for p in bridge.trainable_parameters() if p.requires_grad]
    p0_list = [p.detach().clone() for p in trainable]

    def _eval_rows(items):
        bridge.train_mode(False)
        total = 0.0
        with torch.no_grad():
            for ep in items:
                vl = bridge.forward_loss_stream(
                    [ep.tokens],
                    [ep.token_types],
                    [ep.token_mask],
                    [ep.n_think_steps],
                    [ep.user],
                    [ep.reply],
                    histories=[ep.history],
                )
                total += float(vl.item())
        return total / max(1, len(items))

    val_before = _eval_rows(anchor_val)
    opt = torch.optim.AdamW(
        bridge.parameter_groups(lr_brain=lr, lr_lora=lr * 0.2, weight_decay=0.02)
    )
    rng = random.Random(seed)
    bridge.train_mode(True)
    n_half = max(1, batch_size // 2)
    for _ in range(max(1, int(steps))):
        batch = []
        for _ in range(n_half):
            batch.append(rng.choice(hot))
        for _ in range(max(1, batch_size - len(batch))):
            batch.append(rng.choice(anchor_train))
        opt.zero_grad(set_to_none=True)
        loss = bridge.forward_loss_stream(
            [ep.tokens for ep in batch],
            [ep.token_types for ep in batch],
            [ep.token_mask for ep in batch],
            [ep.n_think_steps for ep in batch],
            [ep.user for ep in batch],
            [ep.reply for ep in batch],
            histories=[ep.history for ep in batch],
        )
        if anchor_lambda > 0.0 and trainable:
            reg = sum((p - p0).pow(2).mean() for p, p0 in zip(trainable, p0_list)) / float(len(trainable))
            loss = loss + float(anchor_lambda) * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 0.5)
        opt.step()

    val_after = _eval_rows(anchor_val)
    if (not math.isfinite(val_after)) or (val_after > val_before + float(max_val_increase)):
        bridge.load_adapter_state(before_state)
        return SleepReport(True, True, len(hot), int(steps), val_before, val_after, "rollback_val_degraded")

    # Synaptic homeostasis on successful wake-up.
    replay_buffer.clear()
    core.associative.decay(0.92)
    core.synaptic.decay(0.95, 0.98)
    return SleepReport(True, False, len(hot), int(steps), val_before, val_after, "consolidated")

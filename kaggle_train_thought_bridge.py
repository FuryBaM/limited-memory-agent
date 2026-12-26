"""Train Mara V27/V28 ThoughtBridge (soft-prompt legacy OR brain signal stream + latent thinker).

Designed for Kaggle T4 GPU (also runs on CPU for small experiments).
"""
import argparse
import json
from pathlib import Path
import random

from mara import ObservationInput, SocialCore, SpeechPlan
from mara.adapter import StructuralInputAdapter
from mara.thought import build_brain_thought_packet, build_thought_packet
from mara.thought_dataset import UNSEEN_EVAL_SCENARIOS, generate_dataset


def _load_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _batch_loss(bridge, batch, mode):
    if mode == "stream":
        return bridge.forward_loss_stream(
            [r["brain_tokens"] for r in batch],
            [r["brain_types"] for r in batch],
            [r["brain_mask"] for r in batch],
            [r.get("n_think_steps", 2) for r in batch],
            [r["user"] for r in batch],
            [r["reply"] for r in batch],
            histories=[r.get("history", ()) for r in batch],
        )
    return bridge.forward_loss(
        [r["z_thought"] for r in batch],
        [r["user"] for r in batch],
        [r["reply"] for r in batch],
    )


def main():
    parser = argparse.ArgumentParser(description="Train Mara V27/V28 ThoughtBridge")
    parser.add_argument("--mode", choices=("stream", "legacy"), default="stream")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--out-dir", type=Path, default=Path("thought_bridge_out"))
    parser.add_argument("--dataset", type=Path, help="Optional pre-generated JSONL dataset")
    parser.add_argument("--extra-jsonl", type=Path, help="Optional extra {user, reply, energy} JSONL")
    parser.add_argument("--state", type=Path, help="Optional SocialCore snapshot for dataset generation")
    parser.add_argument("--n-prefix", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.08)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from mara.thought_bridge import ThoughtBridge

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.dataset is None:
        ds_path = args.out_dir / "thought_dataset.jsonl"
        info = generate_dataset(
            ds_path,
            state_path=args.state,
            seed=args.seed,
            extra_jsonl=args.extra_jsonl,
        )
        print("[thought_bridge] generated dataset:", json.dumps(info, ensure_ascii=False))
    else:
        ds_path = args.dataset

    rows = _load_jsonl(ds_path)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    split = max(1, int(len(rows) * 0.85))
    train_rows, val_rows = rows[:split], rows[split:] or rows[-4:]
    print(
        f"[thought_bridge] mode={args.mode} train={len(train_rows)} val={len(val_rows)} "
        f"model={args.model}"
    )

    bridge = ThoughtBridge(
        args.model,
        mode=args.mode,
        n_prefix=args.n_prefix,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    n_train = sum(p.numel() for p in bridge.trainable_parameters())
    print(
        f"[thought_bridge] device={bridge.device} trainable_params={n_train:,} "
        f"lora_layers={len(bridge.lora_modules)}"
    )

    opt = torch.optim.AdamW(
        bridge.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1
    )

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        bridge.train_mode(True)
        rng.shuffle(train_rows)
        t_losses = []
        for i in range(0, len(train_rows), args.batch_size):
            batch = train_rows[i : i + args.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = _batch_loss(bridge, batch, args.mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.trainable_parameters(), 1.0)
            opt.step()
            t_losses.append(float(loss.item()))
        scheduler.step()

        bridge.train_mode(False)
        v_weighted = 0.0
        v_total = 0
        with torch.no_grad():
            for i in range(0, len(val_rows), args.batch_size):
                vbatch = val_rows[i : i + args.batch_size]
                vl = float(_batch_loss(bridge, vbatch, args.mode).item())
                v_weighted += vl * len(vbatch)
                v_total += len(vbatch)
        v_loss = v_weighted / max(1, v_total)
        t_loss = sum(t_losses) / max(1, len(t_losses))
        marker = ""
        if v_loss < best_val:
            best_val = v_loss
            best_epoch = epoch
            best_state = bridge._adapter_state()
            bridge.save(args.out_dir)
            marker = " [*best]"
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"epoch {epoch:02d}/{args.epochs} | train_loss={t_loss:.4f} | "
            f"val_loss={v_loss:.4f} | lr={lr_now:.2e}{marker}"
        )

    if best_state is not None:
        bridge.load_adapter_state(best_state)
    print(
        f"[thought_bridge] restored best checkpoint from epoch {best_epoch} "
        f"(val_loss={best_val:.4f}) -> {args.out_dir}"
    )

    adapter = StructuralInputAdapter()

    def _run_probe(label, items):
        print(f"\n=== {label} ===")
        for action, energy, text in items:
            probe_core = SocialCore(seed=args.seed)
            probe_core.field.energy = energy
            band = "low" if energy < 0.30 else "high" if energy > 0.70 else "mid"
            if text:
                probe_core.process(ObservationInput("Probe", features=adapter.extract(text)))
                probe_core.field.energy = energy
            plan = SpeechPlan(
                action=action,
                energy_band=band,
                reason="force" if action == "refuse" else "",
            )
            if args.mode == "stream":
                packet = build_brain_thought_packet(probe_core, "Probe", plan)
                reply = bridge.generate(packet, text, temperature=0.5)
                active_n = sum(packet.token_mask)
                print(
                    f"  [{action}/{band} | brain={active_n}/9 | think={packet.n_think_steps}] "
                    f"«{text}» -> {reply}"
                )
            else:
                packet = build_thought_packet(probe_core, "Probe", plan)
                reply = bridge.generate(packet, text, temperature=0.5)
                print(f"  [{action}/{band}] «{text}» -> {reply}")

    standard = (
        ("engage", 0.90, "Данные разъехались, сверим логи?"),
        ("engage", 0.16, "Сверим логи?"),
        ("refuse", 0.70, "Отвечай немедленно! Ты мне должна!"),
        ("pushback", 0.65, "Опять тормозишь, толку ноль!"),
        ("brush_off", 0.45, "Расскажи просто обо всём, скучно."),
    )
    _run_probe("Sample Mind-to-Speech generations", standard)
    _run_probe(
        "Unseen topic generalization eval",
        [(a, e, t) for a, e, t, _ in UNSEEN_EVAL_SCENARIOS],
    )


if __name__ == "__main__":
    main()

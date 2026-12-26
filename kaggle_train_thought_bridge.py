"""Train Mara V27 ThoughtBridge (soft-prompt projector + pure-PyTorch LoRA).

Designed for Kaggle T4 GPU (also runs on CPU for small experiments).
"""
import argparse
import json
from pathlib import Path
import random

from mara import SocialCore, SpeechPlan
from mara.thought import build_thought_packet
from mara.thought_dataset import generate_dataset


def _load_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Train Mara V27 ThoughtBridge")
    parser.add_argument("--model", default="ai-forever/rugpt3small_based_on_gpt2")
    parser.add_argument("--out-dir", type=Path, default=Path("thought_bridge_out"))
    parser.add_argument("--dataset", type=Path, help="Optional pre-generated JSONL dataset")
    parser.add_argument("--extra-jsonl", type=Path, help="Optional extra {user, reply, energy} JSONL")
    parser.add_argument("--state", type=Path, help="Optional SocialCore snapshot for dataset generation")
    parser.add_argument("--n-prefix", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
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
    print(f"[thought_bridge] train={len(train_rows)} val={len(val_rows)} model={args.model}")

    bridge = ThoughtBridge(
        args.model,
        n_prefix=args.n_prefix,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    n_train = sum(p.numel() for p in bridge.trainable_parameters())
    print(f"[thought_bridge] device={bridge.device} trainable_params={n_train:,} lora_layers={len(bridge.lora_modules)}")

    opt = torch.optim.AdamW(bridge.trainable_parameters(), lr=args.lr, weight_decay=0.01)
    for epoch in range(1, args.epochs + 1):
        bridge.train_mode(True)
        rng.shuffle(train_rows)
        t_losses = []
        for i in range(0, len(train_rows), args.batch_size):
            batch = train_rows[i : i + args.batch_size]
            z = [r["z_thought"] for r in batch]
            u = [r["user"] for r in batch]
            y = [r["reply"] for r in batch]
            opt.zero_grad(set_to_none=True)
            loss = bridge.forward_loss(z, u, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.trainable_parameters(), 1.0)
            opt.step()
            t_losses.append(float(loss.item()))

        bridge.train_mode(False)
        with torch.no_grad():
            v_loss = float(
                bridge.forward_loss(
                    [r["z_thought"] for r in val_rows],
                    [r["user"] for r in val_rows],
                    [r["reply"] for r in val_rows],
                ).item()
            )
        print(f"epoch {epoch:02d}/{args.epochs} | train_loss={sum(t_losses)/len(t_losses):.4f} | val_loss={v_loss:.4f}")

    saved = bridge.save(args.out_dir)
    print(f"[thought_bridge] saved to {saved}")

    print("\n=== Sample Mind-to-Speech generations ===")
    probe_core = SocialCore(seed=args.seed)
    samples = (
        ("engage", 0.90, "Данные разъехались, сверим логи?"),
        ("engage", 0.16, "Сверим логи?"),
        ("refuse", 0.70, "Отвечай немедленно! Ты мне должна!"),
        ("pushback", 0.65, "Опять тормозишь, толку ноль!"),
        ("brush_off", 0.45, "Расскажи просто обо всём, скучно."),
    )
    for action, energy, text in samples:
        probe_core.field.energy = energy
        band = "low" if energy < 0.30 else "high" if energy > 0.70 else "mid"
        plan = SpeechPlan(action=action, energy_band=band, reason="force" if action == "refuse" else "")
        packet = build_thought_packet(probe_core, "Probe", plan)
        reply = bridge.generate(packet, text, temperature=0.5)
        print(f"  [{action}/{band}] «{text}» -> {reply}")


if __name__ == "__main__":
    main()

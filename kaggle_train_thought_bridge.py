"""Train Mara V27/V28.1 ThoughtBridge (soft-prompt legacy OR brain signal stream + latent thinker).

Designed for Kaggle T4 GPU (also runs on CPU for small experiments).
"""
import argparse
from collections import defaultdict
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


def _stratified_split(rows, rng, train_frac=0.85):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r.get("action", "unknown")].append(r)
    train_rows, val_rows = [], []
    for items in buckets.values():
        rng.shuffle(items)
        if len(items) == 1:
            train_rows.extend(items)
            continue
        k = max(1, min(len(items) - 1, int(len(items) * train_frac)))
        train_rows.extend(items[:k])
        val_rows.extend(items[k:])
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    if not val_rows:
        val_rows = train_rows[-4:]
    return train_rows, val_rows


def _make_step_grouped_batches(rows, batch_size, rng, mode):
    if mode != "stream":
        shuffled = list(rows)
        rng.shuffle(shuffled)
        return [shuffled[i : i + batch_size] for i in range(0, len(shuffled), batch_size)]
    buckets = defaultdict(list)
    for r in rows:
        buckets[int(r.get("n_think_steps", 2))].append(r)
    batches = []
    for items in buckets.values():
        rng.shuffle(items)
        for i in range(0, len(items), batch_size):
            batches.append(items[i : i + batch_size])
    rng.shuffle(batches)
    return batches


def _make_grad_scaler(torch_mod, enabled):
    if hasattr(torch_mod, "amp") and hasattr(torch_mod.amp, "GradScaler"):
        return torch_mod.amp.GradScaler("cuda", enabled=enabled)
    return torch_mod.cuda.amp.GradScaler(enabled=enabled)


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
    parser = argparse.ArgumentParser(description="Train Mara V27/V28.1 ThoughtBridge")
    parser.add_argument("--mode", choices=("stream", "legacy"), default="stream")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("thought_bridge_out"))
    parser.add_argument("--dataset", type=Path, help="Optional pre-generated JSONL dataset")
    parser.add_argument("--extra-jsonl", type=Path, help="Optional extra {user, reply, energy} JSONL")
    parser.add_argument("--state", type=Path, help="Optional SocialCore snapshot for dataset generation")
    parser.add_argument("--n-prefix", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=4)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lora-lr", type=float, default=3e-5)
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
        print("[thought_bridge] generated dataset:", json.dumps(info, ensure_ascii=False), flush=True)
    else:
        ds_path = args.dataset

    rows = _load_jsonl(ds_path)
    rng = random.Random(args.seed)
    train_rows, val_rows = _stratified_split(rows, rng, train_frac=0.85)
    print(
        f"[thought_bridge] mode={args.mode} train={len(train_rows)} val={len(val_rows)} "
        f"model={args.model} dtype={args.dtype}",
        flush=True,
    )

    bridge = ThoughtBridge(
        args.model,
        mode=args.mode,
        n_prefix=args.n_prefix,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        dtype=args.dtype,
    )
    n_train = sum(p.numel() for p in bridge.trainable_parameters())
    print(
        f"[thought_bridge] device={bridge.device} model_dtype={bridge.model_dtype} "
        f"emb_std={bridge.emb_std:.4f} chat_template={bridge._uses_chat_template()} "
        f"trainable_params={n_train:,} lora_layers={len(bridge.lora_modules)} "
        f"lr_brain={args.lr:.1e} lr_lora={args.lora_lr:.1e} grad_accum={args.grad_accum}",
        flush=True,
    )

    groups = bridge.parameter_groups(
        lr_brain=args.lr, lr_lora=args.lora_lr, weight_decay=args.weight_decay
    )
    opt = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1
    )
    use_scaler = bridge.device.type == "cuda" and bridge.model_dtype == torch.float16
    scaler = _make_grad_scaler(torch, enabled=use_scaler)
    accum = max(1, int(args.grad_accum))

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        bridge.train_mode(True)
        batches = _make_step_grouped_batches(train_rows, args.batch_size, rng, args.mode)
        t_losses = []
        opt.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(batches, 1):
            loss = _batch_loss(bridge, batch, args.mode)
            t_losses.append(float(loss.item()))
            scaled_loss = loss / float(accum)
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            if step_idx % accum == 0 or step_idx == len(batches):
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(bridge.trainable_parameters(), 1.0)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
        scheduler.step()

        bridge.train_mode(False)
        v_batches = _make_step_grouped_batches(val_rows, args.batch_size, random.Random(0), args.mode)
        v_weighted = 0.0
        v_total = 0
        with torch.no_grad():
            for vbatch in v_batches:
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
        lr_now = opt.param_groups[0]["lr"]
        scale_info = ""
        if bridge.brain_encoder is not None and bridge.thinker is not None:
            scale_info = (
                f" | s_enc={float(bridge.brain_encoder.out_scale.item()):.4f}"
                f" s_th={float(bridge.thinker.out_scale.item()):.4f}"
            )
        print(
            f"epoch {epoch:02d}/{args.epochs} | train_loss={t_loss:.4f} | "
            f"val_loss={v_loss:.4f} | lr={lr_now:.2e}{scale_info}{marker}",
            flush=True,
        )

    if best_state is not None:
        bridge.load_adapter_state(best_state)
    print(
        f"[thought_bridge] restored best checkpoint from epoch {best_epoch} "
        f"(val_loss={best_val:.4f}) -> {args.out_dir}",
        flush=True,
    )

    adapter = StructuralInputAdapter()

    def _run_probe(label, items):
        print(f"\n=== {label} ===", flush=True)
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
                    f"«{text}» -> {reply}",
                    flush=True,
                )
            else:
                packet = build_thought_packet(probe_core, "Probe", plan)
                reply = bridge.generate(packet, text, temperature=0.5)
                print(f"  [{action}/{band}] «{text}» -> {reply}", flush=True)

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

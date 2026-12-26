"""Train Mara V27/V28.1/V29 ThoughtBridge.

Modes:
- drive  (V29 default): label-free continuous brain drives + LatentThinker + Stage 2 SimPO
- stream (V28.1): brain signal stream + LatentThinker
- legacy (V27): single 64D z_thought soft-prompt projector
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from mara import (
    ObservationInput,
    SocialCore,
    SpeechPlan,
    perception_to_features,
)
from mara.adapter import StructuralInputAdapter
from mara.thought import (
    build_brain_thought_packet,
    build_drive_thought_packet,
    build_thought_packet,
)
from mara.thought_dataset import (
    PERCEPTION_DATASET,
    PERCEPTION_EVAL_SET,
    UNSEEN_EVAL_SCENARIOS,
    generate_dataset,
    generate_preference_dataset,
)


def _load_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _stratified_split(rows, rng, key="action", train_frac=0.85):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r.get(key, "unknown")].append(r)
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


def _make_step_grouped_batches(rows, batch_size, rng, mode, step_key="n_think_steps"):
    if mode == "legacy":
        shuffled = list(rows)
        rng.shuffle(shuffled)
        return [shuffled[i : i + batch_size] for i in range(0, len(shuffled), batch_size)]
    buckets = defaultdict(list)
    for r in rows:
        buckets[int(r.get(step_key, 2))].append(r)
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
    if mode == "drive":
        if getattr(bridge, "use_assoc", False) and "v31_tokens" in batch[0]:
            toks = [r["v31_tokens"] for r in batch]
            typs = [r["v31_types"] for r in batch]
            msks = [r["v31_mask"] for r in batch]
        else:
            toks = [r["drive_tokens"] for r in batch]
            typs = [r["drive_types"] for r in batch]
            msks = [r["drive_mask"] for r in batch]
        return bridge.forward_loss_stream(
            toks,
            typs,
            msks,
            [r.get("drive_think_steps", 2) for r in batch],
            [r["user"] for r in batch],
            [r["reply"] for r in batch],
            histories=[r.get("history", ()) for r in batch],
        )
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


def _batch_pref_loss(bridge, batch, args):
    if getattr(bridge, "use_assoc", False) and "v31_tokens" in batch[0]:
        toks = [r["v31_tokens"] for r in batch]
        typs = [r["v31_types"] for r in batch]
        msks = [r["v31_mask"] for r in batch]
    else:
        toks = [r["drive_tokens"] for r in batch]
        typs = [r["drive_types"] for r in batch]
        msks = [r["drive_mask"] for r in batch]
    return bridge.forward_preference_stream_loss(
        toks,
        typs,
        msks,
        [r.get("drive_think_steps", 2) for r in batch],
        [r["user"] for r in batch],
        [r["chosen"] for r in batch],
        [r["rejected"] for r in batch],
        histories=[r.get("history", ()) for r in batch],
        margins=[r.get("margin", 1.0) for r in batch],
        beta=args.pref_beta,
        gamma=args.pref_gamma,
        sft_weight=args.pref_sft_weight,
    )


def main():
    parser = argparse.ArgumentParser(description="Train Mara V27/V28.1/V29 ThoughtBridge")
    parser.add_argument("--mode", choices=("drive", "stream", "legacy"), default="drive")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("thought_bridge_out"))
    parser.add_argument("--dataset", type=Path, help="Optional pre-generated JSONL dataset")
    parser.add_argument("--extra-jsonl", type=Path, help="Optional extra {user, reply, energy} JSONL")
    parser.add_argument("--state", type=Path, help="Optional SocialCore snapshot for dataset generation")
    parser.add_argument("--n-prefix", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=0)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--lora-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--pref-epochs", type=int, default=4)
    parser.add_argument("--pref-lr", type=float, default=1.5e-4)
    parser.add_argument("--pref-beta", type=float, default=2.0)
    parser.add_argument("--pref-gamma", type=float, default=0.5)
    parser.add_argument("--pref-sft-weight", type=float, default=0.25)
    parser.add_argument("--perception-epochs", type=int, default=25)
    parser.add_argument("--perception-lr", type=float, default=1e-3)
    parser.add_argument("--no-assoc", action="store_true", help="Disable V31 AssociativeMemoryLayer tokens")
    parser.add_argument("--no-steering", action="store_true", help="Disable V31.1 BrainActivationSteering hooks")
    parser.add_argument("--steer-layers", type=int, default=8)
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
    train_rows, val_rows = _stratified_split(rows, rng, key="action", train_frac=0.85)
    step_key = "drive_think_steps" if args.mode == "drive" else "n_think_steps"
    print(
        f"[thought_bridge] mode={args.mode} train={len(train_rows)} val={len(val_rows)} "
        f"model={args.model} dtype={args.dtype}",
        flush=True,
    )

    use_perception = args.mode == "drive" and args.perception_epochs > 0
    use_assoc = args.mode == "drive" and not args.no_assoc
    use_steering = args.mode == "drive" and not args.no_steering
    bridge = ThoughtBridge(
        args.model,
        mode=args.mode,
        n_prefix=args.n_prefix,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_perception=use_perception,
        use_assoc=use_assoc,
        use_steering=use_steering,
        n_steer_layers=args.steer_layers,
        dtype=args.dtype,
    )
    n_train = sum(p.numel() for p in bridge.trainable_parameters())
    print(
        f"[thought_bridge] device={bridge.device} model_dtype={bridge.model_dtype} "
        f"emb_std={bridge.emb_std:.4f} chat_template={bridge._uses_chat_template()} "
        f"wernicke={use_perception} assoc={use_assoc} "
        f"steering={use_steering}({bridge.n_steer_layers}L) max_brain_tokens={bridge.max_brain_tokens} "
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
    print("\n=== Stage 1: SFT ===", flush=True)
    for epoch in range(1, args.epochs + 1):
        bridge.train_mode(True)
        batches = _make_step_grouped_batches(train_rows, args.batch_size, rng, args.mode, step_key=step_key)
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
        v_batches = _make_step_grouped_batches(
            val_rows, args.batch_size, random.Random(0), args.mode, step_key=step_key
        )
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
        f"[thought_bridge] Stage 1 best epoch={best_epoch} (val_loss={best_val:.4f}) -> {args.out_dir}",
        flush=True,
    )

    if args.mode == "drive" and args.pref_epochs > 0:
        pref_path = args.out_dir / "drive_preferences.jsonl"
        p_info = generate_preference_dataset(pref_path, state_path=args.state, seed=args.seed)
        print("\n=== Stage 2: SimPO preference alignment ===", flush=True)
        print("[thought_bridge] generated preferences:", json.dumps(p_info, ensure_ascii=False), flush=True)
        p_rows = _load_jsonl(pref_path)
        p_rng = random.Random(args.seed + 17)
        p_train, p_val = _stratified_split(p_rows, p_rng, key="kind", train_frac=0.80)
        print(
            f"[thought_bridge] pref_train={len(p_train)} pref_val={len(p_val)} "
            f"beta={args.pref_beta} gamma={args.pref_gamma} sft_w={args.pref_sft_weight}",
            flush=True,
        )
        p_opt = torch.optim.AdamW(
            bridge.parameter_groups(
                lr_brain=args.pref_lr,
                lr_lora=args.lora_lr * 0.5,
                weight_decay=args.weight_decay,
            )
        )
        p_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            p_opt, T_max=max(1, args.pref_epochs), eta_min=args.pref_lr * 0.1
        )
        p_scaler = _make_grad_scaler(torch, enabled=use_scaler)
        best_pref = float("inf")
        best_pref_epoch = 0
        best_pref_state = best_state
        for ep in range(1, args.pref_epochs + 1):
            bridge.train_mode(True)
            p_batches = _make_step_grouped_batches(
                p_train, 1, p_rng, "drive", step_key="drive_think_steps"
            )
            tr_losses, tr_accs = [], []
            p_opt.zero_grad(set_to_none=True)
            for s_idx, batch in enumerate(p_batches, 1):
                loss, acc = _batch_pref_loss(bridge, batch, args)
                tr_losses.append(float(loss.item()))
                tr_accs.append(acc)
                sl = loss / float(accum)
                if use_scaler:
                    p_scaler.scale(sl).backward()
                else:
                    sl.backward()
                if s_idx % accum == 0 or s_idx == len(p_batches):
                    if use_scaler:
                        p_scaler.unscale_(p_opt)
                    torch.nn.utils.clip_grad_norm_(bridge.trainable_parameters(), 1.0)
                    if use_scaler:
                        p_scaler.step(p_opt)
                        p_scaler.update()
                    else:
                        p_opt.step()
                    p_opt.zero_grad(set_to_none=True)
            p_sched.step()

            bridge.train_mode(False)
            vl_sum = va_sum = v_n = 0.0
            with torch.no_grad():
                for item in p_val:
                    vl, va = _batch_pref_loss(bridge, [item], args)
                    vl_sum += float(vl.item())
                    va_sum += va
                    v_n += 1.0
            v_ploss = vl_sum / max(1.0, v_n)
            v_pacc = va_sum / max(1.0, v_n)
            t_ploss = sum(tr_losses) / max(1, len(tr_losses))
            t_pacc = sum(tr_accs) / max(1, len(tr_accs))
            marker = ""
            if v_ploss < best_pref:
                best_pref = v_ploss
                best_pref_epoch = ep
                best_pref_state = bridge._adapter_state()
                bridge.save(args.out_dir)
                marker = " [*best-pref]"
            print(
                f"pref {ep:02d}/{args.pref_epochs} | train_loss={t_ploss:.4f} acc={t_pacc:.2f} | "
                f"val_loss={v_ploss:.4f} acc={v_pacc:.2f}{marker}",
                flush=True,
            )
        if best_pref_state is not None:
            bridge.load_adapter_state(best_pref_state)
        print(
            f"[thought_bridge] Stage 2 best pref_epoch={best_pref_epoch} "
            f"(val_pref_loss={best_pref:.4f}) -> {args.out_dir}",
            flush=True,
        )

    if bridge.perception_head is not None and args.perception_epochs > 0:
        print("\n=== Stage 3: Wernicke PerceptionHead training ===", flush=True)
        tr_texts = [t for t, _ in PERCEPTION_DATASET]
        tr_tgts = torch.tensor([y for _, y in PERCEPTION_DATASET], dtype=torch.float32)
        ev_texts = [t for t, _ in PERCEPTION_EVAL_SET]
        ev_tgts = torch.tensor([y for _, y in PERCEPTION_EVAL_SET], dtype=torch.float32)

        def _extract_batched(texts, bs=16):
            chunks = []
            for i in range(0, len(texts), bs):
                chunks.append(bridge.extract_user_hidden(texts[i : i + bs]).detach().cpu())
            return torch.cat(chunks, dim=0)

        h_train = _extract_batched(tr_texts)
        h_eval = _extract_batched(ev_texts)
        print(
            f"[wernicke] cached hidden states: train={tuple(h_train.shape)} eval={tuple(h_eval.shape)}",
            flush=True,
        )
        w_opt = torch.optim.AdamW(
            bridge.perception_head.parameters(), lr=args.perception_lr, weight_decay=0.02
        )
        w_rng = random.Random(args.seed + 31)
        best_w = float("inf")
        best_w_ep = 0
        best_w_state = None
        idx_list = list(range(len(tr_texts)))
        for ep in range(1, args.perception_epochs + 1):
            bridge.perception_head.train()
            w_rng.shuffle(idx_list)
            tr_l = []
            for i in range(0, len(idx_list), 16):
                b_idx = idx_list[i : i + 16]
                w_opt.zero_grad(set_to_none=True)
                loss, _ = bridge.forward_perception_loss(h_train[b_idx], tr_tgts[b_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bridge.perception_head.parameters(), 1.0)
                w_opt.step()
                tr_l.append(float(loss.item()))
            bridge.perception_head.eval()
            with torch.no_grad():
                ev_loss, ev_logits = bridge.forward_perception_loss(h_eval, ev_tgts)
                ev_l = float(ev_loss.item())
                ev_probs = torch.sigmoid(ev_logits).cpu()
                ev_bin = (ev_probs >= 0.5).float()
                tgt_bin = (ev_tgts >= 0.5).float()
                ev_acc = float((ev_bin == tgt_bin).float().mean().item())
            marker = ""
            if ev_l < best_w:
                best_w = ev_l
                best_w_ep = ep
                best_w_state = bridge._adapter_state()
                bridge.save(args.out_dir)
                marker = " [*best-wernicke]"
            if ep == 1 or ep % 5 == 0 or marker:
                print(
                    f"wernicke {ep:02d}/{args.perception_epochs} | train_loss={sum(tr_l)/len(tr_l):.4f} | "
                    f"eval_loss={ev_l:.4f} | bit_acc={ev_acc:.3f}{marker}",
                    flush=True,
                )
        if best_w_state is not None:
            bridge.load_adapter_state(best_w_state)
        print(
            f"[wernicke] restored best epoch={best_w_ep} (eval_loss={best_w:.4f}) -> {args.out_dir}",
            flush=True,
        )
        print("\n=== Wernicke held-out perception eval ===", flush=True)
        for text, tgt in PERCEPTION_EVAL_SET:
            pt = bridge.perceive(text)
            print(
                f"  [c={pt.coercion:.2f} p={pt.pressure:.2f} x={pt.contradiction:.2f} "
                f"w={pt.warmth:.2f} f={pt.friction:.2f} s={pt.surprise:.2f}] "
                f"(tgt={tuple(round(v, 1) for v in tgt)}) «{text}»",
                flush=True,
            )

    adapter = StructuralInputAdapter()

    def _run_probe(label, items):
        print(f"\n=== {label} ===", flush=True)
        for action, energy, text in items:
            probe_core = SocialCore(seed=args.seed)
            probe_core.field.energy = energy
            band = "low" if energy < 0.30 else "high" if energy > 0.70 else "mid"
            d = None
            pt = None
            if text:
                if bridge.perception_head is not None and args.mode == "drive":
                    pt = bridge.perceive(text)
                    feats = perception_to_features(pt, text)
                else:
                    feats = adapter.extract(text)
                d = probe_core.process(ObservationInput("Probe", features=feats))
                probe_core.field.energy = energy
            if args.mode == "drive":
                packet = build_drive_thought_packet(
                    probe_core, "Probe", d, initiative=(action == "initiate")
                )
                reply = bridge.generate(packet, text, temperature=0.5)
                heard = f" hear(c={pt.coercion:.2f} w={pt.warmth:.2f} f={pt.friction:.2f})" if pt else ""
                active_toks = sum(packet.all_tokens()[2]) if bridge.use_assoc else sum(packet.token_mask)
                total_toks = len(packet.all_tokens()[2]) if bridge.use_assoc else len(packet.token_mask)
                print(
                    f"  [e={packet.energy:.2f} trust={packet.trust:.2f} "
                    f"bnd={packet.boundary_drive:.2f} appr={packet.approach_drive:+.2f} | "
                    f"brain={active_toks}/{total_toks} | think={packet.n_think_steps} | "
                    f"max={packet.max_tokens}]{heard} «{text}» -> {reply}",
                    flush=True,
                )
            elif args.mode == "stream":
                plan = SpeechPlan(
                    action=action,
                    energy_band=band,
                    reason="force" if action == "refuse" else "",
                )
                packet = build_brain_thought_packet(probe_core, "Probe", plan)
                reply = bridge.generate(packet, text, temperature=0.5)
                print(
                    f"  [{action}/{band} | brain={sum(packet.token_mask)}/9 | think={packet.n_think_steps}] "
                    f"«{text}» -> {reply}",
                    flush=True,
                )
            else:
                plan = SpeechPlan(
                    action=action,
                    energy_band=band,
                    reason="force" if action == "refuse" else "",
                )
                packet = build_thought_packet(probe_core, "Probe", plan)
                reply = bridge.generate(packet, text, temperature=0.5)
                print(f"  [{action}/{band}] «{text}» -> {reply}", flush=True)

    standard = (
        ("engage", 0.90, "Данные разъехались, сверим логи?"),
        ("engage", 0.16, "Сверим логи?"),
        ("engage", 0.80, "Ты мне нравишься."),
        ("engage", 0.78, "Ты очень красивая."),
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

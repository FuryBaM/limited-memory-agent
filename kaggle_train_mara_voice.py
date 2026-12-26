"""Train Mara V32 MaraVoiceLM-46M (custom compact Russian speech cortex) on Kaggle T4.

Pipeline:
- Stage A: Train lossless pure-Python byte-level BPE tokenizer (16K vocab).
- Stage B: (Optional) Distill diverse Russian dialogues from a teacher LM (freed before Stage C).
- Stage C: Resumable fp16 pretraining on local books + distilled dialogues + optional HF streaming.
- Stage D: (Optional) Align pretrained MaraVoice-46M directly to SocialCore via V31.1 3-stage trainer.
"""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

from mara.voice_lm import MaraVoiceConfig, create_mara_voice_lm, load_mara_voice_lm
from mara.voice_tokenizer import MaraByteTokenizer

DISTILL_PROMPTS = (
    "Объясни простыми словами, как устроена память у человека.",
    "Дай спокойный совет, если человек устал и не может сосредоточиться.",
    "Что ответить собеседнику, который просит помочь разобраться с ошибкой в расчётах?",
    "Как мягко, но твёрдо отказать человеку, который давит и приказывает?",
    "Что сказать в ответ на искренний комплимент?",
    "Коротко объясни, как спасти пересоленный суп.",
    "Как начать учить новый язык, чтобы не бросить через неделю?",
    "Расскажи, как спланировать короткую поездку на выходные.",
    "Что делать, если не удаётся уснуть после долгого дня?",
    "Как поддержать друга в трудную минуту без банальностей?",
    "Объясни, почему важно проверять границы и уметь говорить нет.",
    "Дай короткий пример живого диалога, где двое спокойно разбирают противоречие.",
    "Как не усложнять простой проект на старте?",
    "Что ответить на грубость, сохраняя спокойствие и уважение к себе?",
    "Опиши тихий дождливый вечер в двух-трёх предложениях.",
    "Как научиться формулировать мысли кратко и понятно?",
)


def _iter_local_texts(paths):
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        if path.is_dir():
            for fp in sorted(path.rglob("*.txt")):
                yield fp.read_text(encoding="utf-8", errors="ignore")
        elif path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("reply") or ""
                    if txt:
                        yield str(txt)
                except json.JSONDecodeError:
                    continue
        else:
            yield path.read_text(encoding="utf-8", errors="ignore")


def _iter_hf_texts(dataset_name, config_name, max_docs):
    from datasets import load_dataset

    ds = (
        load_dataset(dataset_name, config_name, split="train", streaming=True)
        if config_name
        else load_dataset(dataset_name, split="train", streaming=True)
    )
    for i, row in enumerate(ds):
        if i >= max_docs:
            break
        txt = row.get("text") or ""
        if len(txt) >= 80:
            yield txt


def _run_distillation(teacher_name, out_jsonl, n_samples, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[distill] loading teacher={teacher_name} for {n_samples} Russian samples", flush=True)
    tok = AutoTokenizer.from_pretrained(teacher_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        teacher_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    rng = random.Random(seed)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for i in range(n_samples):
            prompt = DISTILL_PROMPTS[i % len(DISTILL_PROMPTS)]
            messages = [
                {"role": "system", "content": "Ты — живой, спокойный и умный собеседник. Пиши по-русски естественно и кратко, на «ты»."},
                {"role": "user", "content": prompt},
            ]
            if getattr(tok, "chat_template", None):
                rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                rendered = f"Вопрос: {prompt}\nОтвет:"
            inp = tok(rendered, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(
                    **inp,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    pad_token_id=tok.pad_token_id,
                )
            ans = tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            if ans:
                text = f"<|user|>{prompt}<|eos|>\n<|mara|>{ans}<|eos|>\n"
                fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                written += 1
            if (i + 1) % 25 == 0 or i + 1 == n_samples:
                print(f"[distill] {i+1}/{n_samples} written={written}", flush=True)
    del model, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return written


def _sample_russian(model, tok, prompt, max_new_tokens=64, temperature=0.8, device="cpu"):
    import torch
    import torch.nn.functional as F

    model.eval()
    ids = tok.encode(prompt, add_special_tokens=True)
    if not ids:
        ids = [tok.bos_token_id]
    cur = torch.tensor([ids], dtype=torch.long, device=device)
    past = None
    out_ids = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            res = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = res.past_key_values
            logits = res.logits[:, -1, :].float() / max(0.1, temperature)
            probs = F.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
            if nxt == tok.eos_token_id:
                break
            out_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
    return tok.decode(out_ids, skip_special_tokens=True).strip()


def _make_grad_scaler(torch_mod, enabled):
    if hasattr(torch_mod, "amp") and hasattr(torch_mod.amp, "GradScaler"):
        return torch_mod.amp.GradScaler("cuda", enabled=enabled)
    return torch_mod.cuda.amp.GradScaler(enabled=enabled)


def main():
    parser = argparse.ArgumentParser(description="Train Mara V32 MaraVoiceLM-46M")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/mara_voice"))
    parser.add_argument("--bridge-out", type=Path, default=Path("/kaggle/working/mara_voice_bridge"))
    parser.add_argument("--corpus", nargs="*", default=["v25/crime_and_punishment.txt"])
    parser.add_argument("--books-dir", type=Path, help="Optional directory of UTF-8 .txt books")
    parser.add_argument("--hf-dataset", default="", help="Optional HF dataset name (e.g. wikimedia/wikipedia)")
    parser.add_argument("--hf-config", default="", help="Optional HF dataset config (e.g. 20231101.ru)")
    parser.add_argument("--hf-max-docs", type=int, default=20000)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="Smoke-test with tiny config")
    parser.add_argument("--distill-teacher", default="", help="Optional teacher HF model (e.g. Qwen/Qwen2.5-1.5B-Instruct)")
    parser.add_argument("--distill-samples", type=int, default=0)
    parser.add_argument("--align-brain", action="store_true", help="Run V31.1 3-stage SocialCore alignment after pretraining")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sources = list(args.corpus)
    if args.books_dir and args.books_dir.exists():
        sources.append(str(args.books_dir))

    # Stage B (optional): Teacher distillation before tokenizer so distilled phrasing enters vocab.
    distill_path = args.out_dir / "distilled_ru.jsonl"
    if args.distill_teacher and args.distill_samples > 0:
        if not (args.resume and distill_path.is_file()):
            _run_distillation(args.distill_teacher, distill_path, args.distill_samples, args.seed)
    if distill_path.is_file():
        sources.append(str(distill_path))

    # Stage A: Pure-Python byte-level BPE tokenizer.
    tok_path = args.out_dir / "mara_tokenizer.json"
    if args.resume and tok_path.is_file():
        tok = MaraByteTokenizer.load(tok_path)
        print(f"[tokenizer] resumed {tok_path} vocab={tok.vocab_size} merges={len(tok.merges)}", flush=True)
    else:
        t0 = time.time()
        tok_texts = list(_iter_local_texts(sources))
        if args.hf_dataset:
            tok_texts.extend(_iter_hf_texts(args.hf_dataset, args.hf_config, min(2000, args.hf_max_docs)))
        vocab_sz = 512 if args.tiny else args.vocab_size
        tok = MaraByteTokenizer.train_from_texts(tok_texts, vocab_size=vocab_sz, max_chars=8_000_000)
        tok.save(tok_path)
        print(
            f"[tokenizer] trained vocab={tok.vocab_size} merges={len(tok.merges)} "
            f"in {time.time()-t0:.1f}s -> {tok_path}",
            flush=True,
        )

    # Pre-tokenize packed stream into uint16/int32 buffer (fast & bounded).
    print("[data] packing token stream...", flush=True)
    token_buf = []
    for txt in _iter_local_texts(sources):
        token_buf.extend(tok.encode(txt))
        token_buf.append(tok.eos_token_id)
    if args.hf_dataset:
        for txt in _iter_hf_texts(args.hf_dataset, args.hf_config, args.hf_max_docs):
            token_buf.extend(tok.encode(txt))
            token_buf.append(tok.eos_token_id)
    min_needed = args.seq_len + 2
    if len(token_buf) < min_needed:
        raise RuntimeError(f"not enough tokens ({len(token_buf)} < {min_needed}); provide larger corpus")
    print(f"[data] total_tokens={len(token_buf):,}", flush=True)

    # Stage C: Pretrain MaraVoiceLM.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cfg = MaraVoiceConfig.tiny(vocab_size=tok.vocab_size) if args.tiny else MaraVoiceConfig(
        vocab_size=tok.vocab_size, max_seq_len=args.seq_len
    )
    state_path = args.out_dir / "train_state.pt"
    start_step = 0
    if args.resume and (args.out_dir / "mara_voice.safetensors").is_file():
        model = load_mara_voice_lm(args.out_dir, device=device)
        print(f"[voice_lm] resumed weights from {args.out_dir}", flush=True)
    else:
        model = create_mara_voice_lm(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[voice_lm] device={device} params={n_params:,} (analytical={model.config.param_count():,}) "
        f"layers={model.config.n_layers} d={model.config.hidden_size} vocab={model.config.vocab_size}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = _make_grad_scaler(torch, enabled=use_amp)
    if args.resume and state_path.is_file():
        st = torch.load(state_path, map_location=device)
        opt.load_state_dict(st["opt"])
        start_step = int(st.get("step", 0))
        print(f"[voice_lm] resumed optimizer at step {start_step}", flush=True)

    def _lr_at(step):
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        prog = max(0.0, min(1.0, prog))
        return args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))

    rng = random.Random(args.seed + start_step)
    max_start = len(token_buf) - (args.seq_len + 1)
    t_start = time.time()
    tokens_seen = 0
    model.train()

    for step in range(start_step + 1, args.max_steps + 1):
        lr_now = _lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            starts = [rng.randint(0, max_start) for _ in range(args.batch_size)]
            xs = [token_buf[s : s + args.seq_len] for s in starts]
            ys = [token_buf[s + 1 : s + args.seq_len + 1] for s in starts]
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            # Shift labels handled in forward(): pass full length with labels=x_t when using input_ids.
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=x_t, labels=x_t)
                    loss = out.loss / float(args.grad_accum)
                scaler.scale(loss).backward()
            else:
                out = model(input_ids=x_t, labels=x_t)
                loss = out.loss / float(args.grad_accum)
                loss.backward()
            step_loss += float(loss.item())
            tokens_seen += args.batch_size * args.seq_len

        if use_amp:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if step == 1 or step % 50 == 0 or step == args.max_steps:
            elapsed = max(1e-3, time.time() - t_start)
            tps = tokens_seen / elapsed
            sample = _sample_russian(model, tok, "Привет, ", max_new_tokens=32, device=device)
            print(
                f"step {step:05d}/{args.max_steps} | loss={step_loss:.4f} | lr={lr_now:.2e} | "
                f"tok/s={tps:,.0f} | sample: «{sample[:80]}»",
                flush=True,
            )
            model.train()

        if step % args.save_every == 0 or step == args.max_steps:
            model.save_pretrained(args.out_dir)
            torch.save({"step": step, "opt": opt.state_dict()}, state_path)
            print(f"[voice_lm] checkpoint saved at step {step} -> {args.out_dir}", flush=True)

    # Stage D (optional): Align MaraVoice-46M directly to SocialCore with V31.1 3-stage trainer.
    if args.align_brain:
        print("\n=== Stage D: Aligning MaraVoiceLM to SocialCore (V31.1 pipeline) ===", flush=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "kaggle_train_thought_bridge.py"),
            "--mode", "drive",
            "--model", str(args.out_dir),
            "--out-dir", str(args.bridge_out),
            "--lora-r", "0",
            "--steer-layers", "4",
            "--epochs", "10",
            "--pref-epochs", "4",
            "--perception-epochs", "25",
            "--batch-size", "4",
            "--grad-accum", "2",
            "--lr", "6e-4",
            "--seed", str(args.seed),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

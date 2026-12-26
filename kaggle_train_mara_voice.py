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


_SPECIAL_TAGS = ("<|bos|>", "<|eos|>", "<|user|>", "<|mara|>", "<|sys|>", "<|pad|>")


def _is_clean_russian_line(line: str, min_cyrillic_ratio: float = 0.55) -> bool:
    """Return True if a line is predominantly clean Cyrillic without foreign/formula noise."""
    s = line
    for tag in _SPECIAL_TAGS:
        s = s.replace(tag, "")
    cyr = 0
    latin = 0
    alpha = 0
    for ch in s:
        if ch.isalpha():
            alpha += 1
            cl = ch.lower()
            if ("а" <= cl <= "я") or cl == "ё":
                cyr += 1
            elif "a" <= cl <= "z":
                latin += 1
    if cyr < 1 or alpha == 0:
        return False
    weird = alpha - cyr - latin
    if (cyr / alpha) < min_cyrillic_ratio:
        return False
    if weird > 1 or (weird / alpha) > 0.05:
        return False
    return True


def _clean_russian_text(text: str, min_cyrillic_ratio: float = 0.55) -> str:
    """Filter non-Cyrillic/noisy lines from prose or dialogue texts."""
    if not text:
        return ""
    is_dialogue = "<|user|>" in text or "<|mara|>" in text
    kept = [
        ln
        for ln in text.splitlines()
        if ln.strip() and _is_clean_russian_line(ln, min_cyrillic_ratio=min_cyrillic_ratio)
    ]
    if not kept:
        return ""
    joined = "\n".join(kept).strip()
    if is_dialogue:
        if "<|user|>" not in joined or "<|mara|>" not in joined:
            return ""
        return joined
    return joined if len(joined) >= 16 else ""


def _iter_local_texts(paths, clean_ru: bool = True):
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        if path.is_dir():
            for fp in sorted(path.rglob("*.txt")):
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                if clean_ru:
                    txt = _clean_russian_text(txt)
                if txt:
                    yield txt
        elif path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("reply") or ""
                    if txt:
                        txt = str(txt)
                        if clean_ru:
                            txt = _clean_russian_text(txt)
                        if txt:
                            yield txt
                except json.JSONDecodeError:
                    continue
        else:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            if clean_ru:
                txt = _clean_russian_text(txt)
            if txt:
                yield txt


def _extract_row_text(row: dict) -> str:
    """Extract clean Russian text or dialogue turn from diverse HuggingFace dataset schemas."""
    if not isinstance(row, dict):
        return ""
    # Skip explicitly irrelevant negative samples (e.g., Den4ikAI/russian_dialogues).
    rel = row.get("relevance")
    if rel is not None and str(rel).strip() in ("0", "False", "false"):
        return ""

    # Pair schemas: question/answer, context/response, prompt/completion, user/assistant
    for q_key, a_key in (
        ("question", "answer"),
        ("context", "response"),
        ("prompt", "completion"),
        ("user", "assistant"),
    ):
        qv = row.get(q_key)
        av = row.get(a_key)
        if isinstance(qv, str) and isinstance(av, str):
            qs, as_ = qv.strip(), av.strip()
            if qs and as_:
                return f"<|user|>{qs}<|eos|>\n<|mara|>{as_}<|eos|>\n"

    # Multi-turn schemas: messages / conversations / dialog / dialogue
    for list_key in ("messages", "conversations", "dialog", "dialogue"):
        items = row.get(list_key)
        if isinstance(items, list) and items:
            parts = []
            for idx, item in enumerate(items):
                if isinstance(item, str):
                    s = item.strip()
                    if s:
                        tag = "<|user|>" if idx % 2 == 0 else "<|mara|>"
                        parts.append(f"{tag}{s}<|eos|>\n")
                elif isinstance(item, dict):
                    role = str(item.get("role") or item.get("from") or "").lower()
                    content = item.get("content") or item.get("value") or ""
                    if isinstance(content, str) and content.strip():
                        tag = "<|mara|>" if role in ("assistant", "gpt", "bot", "mara") else "<|user|>"
                        parts.append(f"{tag}{content.strip()}<|eos|>\n")
            if parts:
                return "".join(parts)

    # Subtitle/parallel translation dict
    tr = row.get("translation")
    if isinstance(tr, dict):
        ru = tr.get("ru")
        if isinstance(ru, str) and ru.strip():
            return ru.strip()

    # Plain literary / encyclopedia text
    for key in ("text", "content", "body"):
        val = row.get(key)
        if isinstance(val, str) and len(val.strip()) >= 20:
            return val.strip()
    return ""


def _parse_hf_source_spec(spec: str):
    parts = spec.split(":")
    if len(parts) == 1:
        return parts[0].strip(), "", 10000
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip(), 10000
    return parts[0].strip(), parts[1].strip(), max(1, int(parts[2]))


def _iter_hf_texts(dataset_name, config_name, max_docs, clean_ru: bool = True):
    from datasets import load_dataset

    ds = (
        load_dataset(dataset_name, config_name, split="train", streaming=True)
        if config_name
        else load_dataset(dataset_name, split="train", streaming=True)
    )
    count = 0
    for row in ds:
        if count >= max_docs:
            break
        txt = _extract_row_text(row)
        if clean_ru and txt:
            txt = _clean_russian_text(txt)
        if len(txt) >= 16:
            count += 1
            yield txt


def _load_hf_sources(specs, clean_ru: bool = True):
    collected = []
    for spec in specs:
        name, cfg, max_docs = _parse_hf_source_spec(spec)
        if not name:
            continue
        try:
            docs = list(_iter_hf_texts(name, cfg, max_docs, clean_ru=clean_ru))
            print(f"[data] loaded {len(docs):,} docs from {name}{(':' + cfg) if cfg else ''}", flush=True)
            collected.extend(docs)
        except Exception as exc:
            print(f"[data] warning: skipped {spec} ({exc})", flush=True)
    return collected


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


def _sample_russian(
    model, tok, prompt, max_new_tokens=64, temperature=0.8, top_k=40, top_p=0.9, device="cpu"
):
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
            if top_k is not None and 0 < top_k < logits.shape[-1]:
                kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                remove_mask = torch.zeros_like(logits, dtype=torch.bool).scatter(
                    -1, sorted_indices, remove
                )
                logits = logits.masked_fill(remove_mask, float("-inf"))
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
    parser.add_argument("--hf-dataset", default="", help="Optional single HF dataset name (e.g. wikimedia/wikipedia)")
    parser.add_argument("--hf-config", default="", help="Optional HF dataset config (e.g. 20231101.ru)")
    parser.add_argument("--hf-max-docs", type=int, default=20000)
    parser.add_argument(
        "--hf-sources",
        nargs="*",
        default=[],
        help="Multiple HF streaming sources formatted as dataset[:config]:max_docs",
    )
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
    parser.add_argument("--no-clean-ru", action="store_true", help="Disable Cyrillic cleanliness filtering of corpus lines")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clean_ru = not args.no_clean_ru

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

    hf_specs = list(args.hf_sources)
    if args.hf_dataset:
        hf_specs.append(f"{args.hf_dataset}:{args.hf_config}:{args.hf_max_docs}")
    hf_docs = _load_hf_sources(hf_specs, clean_ru=clean_ru) if hf_specs else []

    # Stage A: Pure-Python byte-level BPE tokenizer.
    tok_path = args.out_dir / "mara_tokenizer.json"
    if args.resume and tok_path.is_file():
        tok = MaraByteTokenizer.load(tok_path)
        print(f"[tokenizer] resumed {tok_path} vocab={tok.vocab_size} merges={len(tok.merges)}", flush=True)
    else:
        t0 = time.time()
        tok_texts = list(_iter_local_texts(sources, clean_ru=clean_ru))
        if hf_docs:
            sample_hf = hf_docs[: min(4000, len(hf_docs))]
            tok_texts.extend(sample_hf)
        vocab_sz = 512 if args.tiny else args.vocab_size
        tok = MaraByteTokenizer.train_from_texts(tok_texts, vocab_size=vocab_sz, max_chars=8_000_000)
        tok.save(tok_path)
        print(
            f"[tokenizer] trained vocab={tok.vocab_size} merges={len(tok.merges)} "
            f"in {time.time()-t0:.1f}s -> {tok_path}",
            flush=True,
        )

    # Pre-tokenize and interleave all sources (dialogues + books + Wikipedia).
    print("[data] packing interleaved token stream...", flush=True)
    all_docs = list(_iter_local_texts(sources, clean_ru=clean_ru)) + hf_docs
    random.Random(args.seed).shuffle(all_docs)
    has_dialogue = any("<|mara|>" in txt for txt in all_docs)
    sample_prompt = (
        "<|user|>Привет, как дела?<|eos|>\n<|mara|>"
        if has_dialogue
        else "В настоящее время "
    )
    token_buf = []
    for txt in all_docs:
        ids = tok.encode(txt, add_special_tokens=True)
        if not ids:
            continue
        token_buf.extend(ids)
        if ids[-1] != tok.eos_token_id:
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
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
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
            sample = _sample_russian(
                model, tok, sample_prompt, max_new_tokens=32, device=device
            ).replace("\n", " ")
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

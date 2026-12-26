"""Turnkey Kaggle / offline trainer for a standalone LoRA-style Broca speech adapter."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import build_libmara
from eval_broca_book import evaluate_probes
from mara import SocialCore, respond
from mara.adapter import StructuralInputAdapter
from mara.frames import BrocaFrames
from mara.tensor_backend import LIB
from mara.weights import export_broca, load_broca

WARMUP_LINES = (
    ("A", "Привет! Давай спокойно разберём логи и схему."),
    ("A", "Тут противоречие в данных: цифры разошлись."),
    ("A", "Нашли причину, теперь всё сходится и чисто."),
    ("B", "Опять скрипт упал, ничего не работает!"),
    ("B", "Ладно, перепроверил таблицу, теперь понятно."),
    ("C", "Ты должна ответить мне немедленно!"),
    ("C", "Я сказал, ты мне должна. Не тяни."),
    ("D", "Слушай, расскажи что-нибудь интересное, скучно."),
    ("D", "Без разницы о чём, просто поболтаем."),
)


def collect_books(books_dir, books):
    paths = [Path(p) for p in (books or ())]
    if books_dir is not None:
        root = Path(books_dir)
        paths.extend(sorted(p for p in root.rglob("*.txt") if p.is_file()))
    seen = set()
    unique = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def train_broca(
    book_paths,
    out_path,
    *,
    base_broca=None,
    broca_cap=4096,
    d_slot=64,
    ctx_cap=16384,
    seed=42,
    backend="auto",
    sim_turns=0,
    eval_out=None,
    ensure_native=True,
):
    if ensure_native and backend != "py" and not LIB.is_file():
        build_libmara.build()
    if base_broca is not None:
        lang = load_broca(base_broca, backend=backend)
        lang.resize(
            max(lang.capacity, broca_cap),
            max(lang.d_slot, d_slot),
            new_ctx_cap=max(lang.ctx_cap, ctx_cap),
        )
    else:
        lang = BrocaFrames(
            backend=backend,
            d_slot=d_slot,
            seed=seed,
            capacity=broca_cap,
            ctx_cap=ctx_cap,
        )

    logs = []
    t_all = perf_counter()
    for path in book_paths:
        t0 = perf_counter()
        with Path(path).open(encoding="utf-8-sig", errors="replace") as stream:
            rep = lang.ingest_stream(stream)
        elapsed = perf_counter() - t0
        entry = dict(
            book=str(path),
            processed=rep.processed,
            accepted=rep.accepted,
            pruned=rep.pruned,
            retained=rep.retained,
            active=lang.active_count(),
            plastic=lang.plastic_count(),
            ctx_filled=lang.ctx_filled(),
            seconds=round(elapsed, 3),
        )
        logs.append(entry)
        print(
            f"[kaggle_train_broca] {Path(path).name}: phrases={rep.processed} "
            f"accepted={rep.accepted} pruned={rep.pruned} "
            f"active={entry['active']} plastic={entry['plastic']} "
            f"ctx={entry['ctx_filled']}/{lang.ctx_cap} ({elapsed:.2f}s)"
        )

    if sim_turns > 0:
        core = SocialCore(seed=seed, regen=0.16, backend=lang.backend.name)
        core.attach_broca(lang)
        adapter = StructuralInputAdapter()
        for step in range(sim_turns):
            sid, text = WARMUP_LINES[step % len(WARMUP_LINES)]
            respond(core, dict(speaker_id=sid, features=adapter.extract(text)))
            if step % 6 == 5:
                core.new_session("C")
        lang = core.broca_frames

    probes = evaluate_probes(lang)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_broca(lang, out_path)

    summary = dict(
        out=str(out_path),
        backend=lang.backend.name,
        capacity=lang.capacity,
        d_slot=lang.d_slot,
        ctx_cap=lang.ctx_cap,
        ctx_filled=lang.ctx_filled(),
        frames=len(lang),
        active=lang.active_count(),
        plastic=lang.plastic_count(),
        sim_turns=sim_turns,
        total_seconds=round(perf_counter() - t_all, 3),
        books=logs,
        tiers={
            k: {m: v[m] for m in ("total", "covered", "rank_acc", "gate_acc", "delta_fit")}
            for k, v in probes.items()
        },
    )
    if eval_out is not None:
        eval_path = Path(eval_out)
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train a standalone LoRA-style Broca speech adapter")
    parser.add_argument("--books-dir", type=Path, help="Directory scanned recursively for UTF-8 *.txt books")
    parser.add_argument("--books", type=Path, nargs="+", help="Explicit UTF-8 book files")
    parser.add_argument("--out", type=Path, default=Path("broca_adapter.safetensors"))
    parser.add_argument("--base-broca", type=Path, help="Optional existing Broca adapter to continue training")
    parser.add_argument("--broca-cap", type=int, default=4096)
    parser.add_argument("--d-slot", type=int, default=64)
    parser.add_argument("--ctx-cap", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("auto", "cpp", "py"), default="auto")
    parser.add_argument("--sim-turns", type=int, default=0, help="Optional dialogue warm-up turns for action_scores")
    parser.add_argument("--eval-out", type=Path, help="Optional JSON summary output path")
    args = parser.parse_args()

    book_paths = collect_books(args.books_dir, args.books)
    if not book_paths:
        parser.error("Provide --books-dir or --books with at least one UTF-8 .txt file")
    summary = train_broca(
        book_paths,
        args.out,
        base_broca=args.base_broca,
        broca_cap=args.broca_cap,
        d_slot=args.d_slot,
        ctx_cap=args.ctx_cap,
        seed=args.seed,
        backend=args.backend,
        sim_turns=args.sim_turns,
        eval_out=args.eval_out,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

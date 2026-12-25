"""Standalone V25.1 evaluation harness for BrocaSlotProfiles on book corpora."""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

from eval_v19 import messages
from mara import Backend, SocialCore, respond, scale_brain
from mara.adapter import StructuralInputAdapter
from mara.frames import MAX_SLOTS, SLOT, clean_text
from mara.lexicon import TOKEN

ROOT = Path(__file__).resolve().parent
DETACHED_PARTICLES = frozenset({"нибудь", "либо", "таки", "то"})
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")

# 30 fixed probe pairs: 10 per tier (tier, pattern_tuple, good_token, bad_token).
PROBES = (
    # Tier 1: POS (noun <-> verb)
    (1, ("сверим", SLOT), "логи", "разъехались"),
    (1, ("нужно", SLOT), "проверить", "проверка"),
    (1, ("можно", SLOT), "сделать", "действие"),
    (1, ("надо", SLOT), "сказать", "слово"),
    (1, ("хочу", SLOT), "понять", "понятие"),
    (1, ("могу", SLOT), "помочь", "помощь"),
    (1, ("хватит", SLOT), "спорить", "скрипт"),
    (1, ("где", SLOT), "отчёт", "проверить"),
    (1, ("в", SLOT), "комнате", "сказал"),
    (1, ("на", SLOT), "столе", "думать"),
    # Tier 2: explicit case and gender
    (2, ("нужна", SLOT), "проверка", "проверок"),
    (2, ("без", SLOT), "базы", "база"),
    (2, ("нужен", SLOT), "отчёт", "отчёта"),
    (2, ("для", SLOT), "работы", "работа"),
    (2, ("после", SLOT), "работы", "работа"),
    (2, ("из", SLOT), "дома", "дому"),
    (2, ("до", SLOT), "утра", "утром"),
    (2, ("под", SLOT), "столом", "стола"),
    (2, ("перед", SLOT), "домом", "дома"),
    (2, ("через", SLOT), "дорогу", "дорогой"),
    # Tier 3: homonymy of -ь endings
    (3, ("нужна", SLOT), "помощь", "потерь"),
    (3, ("нужна", SLOT), "связь", "дней"),
    (3, ("нужна", SLOT), "цель", "людей"),
    (3, ("нужна", SLOT), "власть", "вещей"),
    (3, ("нужна", SLOT), "часть", "мыслей"),
    (3, ("нужна", SLOT), "жизнь", "дверей"),
    (3, ("без", SLOT), "потерь", "помощь"),
    (3, ("без", SLOT), "вещей", "связь"),
    (3, ("без", SLOT), "людей", "цель"),
    (3, ("без", SLOT), "мыслей", "жизнь"),
)

MINI_CORPUS = "\n".join(
    [
        "Сверим логи. Сверим планы. Сверим цифры. Сверим данные.",
        "Сверим тесты. Сверим файлы. Сверим строки. Сверим блоки.",
        "Нужно проверить. Нужно сделать. Нужно сказать. Нужно понять.",
        "Нужно помочь. Нужно исправить. Нужно уточнить. Нужно пересчитать.",
        "Нужна проверка. Нужна таблица. Нужна схема. Нужна сверка.",
        "Нужна выборка. Нужна подпись. Нужна сводка. Нужна копия.",
        "Без базы. Без платы. Без схемы. Без защиты.",
        "Без траты. Без работы. Без нормы. Без задачи.",
        "Хватит спорить! Хватит кричать! Хватит гадать! Хватит жевать!",
        "Хватит болтать! Хватит ждать! Хватит считать! Хватит бегать!",
        "— Ну, как-нибудь разберёмся, — сказал архимандрит и закрыл пергамент.",
        "Он проверил пере-\nнос и убрал мягкое сло\u00adво перед гипотенузой.",
    ]
    * 3
)


def _reply_tokens(text):
    return [m.group() for m in TOKEN.finditer(text.casefold())]


def _non_broca_sha256(core):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.safetensors"
        core.export_tensors(path)
        tensors, _ = core.backend.load(path)
    h = sha256()
    for name in sorted(tensors):
        if name.startswith(("broca.", "exact.broca.", "high.broca.")):
            continue
        t = tensors[name]
        h.update(name.encode("utf-8"))
        h.update(str(t.shape).encode("ascii"))
        h.update(t.dtype.encode("ascii"))
        h.update(t.bytes())
    return h.hexdigest()


def _rare_book_words(cleaned_text, limit=50):
    input_path = ROOT / "v19/input.txt"
    input_words = set()
    if input_path.is_file():
        input_words = set(_reply_tokens(input_path.read_text(encoding="utf-8")))
    counts = Counter(
        w for w in _reply_tokens(cleaned_text) if len(w) >= 5 and w not in input_words and w.isalpha()
    )
    ranked = sorted(((w, c) for w, c in counts.items() if c < 8), key=lambda kv: (kv[1], kv[0]))
    return [w for w, _ in ranked[:limit]]


def _split_sentences(cleaned_text):
    return [s.strip() for s in _SENTENCE_SPLIT.split(cleaned_text) if s.strip()]


def evaluate_probes(broca_frames):
    by_pattern = {}
    for f in broca_frames.entries.values():
        if SLOT not in f.pattern:
            continue
        obs0 = broca_frames.slot_stats(f.frame_id)[0][0]
        prev = by_pattern.get(f.pattern)
        if prev is None or obs0 > prev[1]:
            by_pattern[f.pattern] = (f, obs0)

    tiers = {
        t: dict(total=0, covered=0, rank_ok=0, gate_ok=0, deltas=[], pairs=[])
        for t in (1, 2, 3)
    }
    b = broca_frames.backend
    d = broca_frames.d_slot
    seed = broca_frames.seed

    for tier, pattern, good, bad in PROBES:
        bucket = tiers[tier]
        bucket["total"] += 1
        found = by_pattern.get(pattern)
        if found is None or found[1] < 3:
            bucket["pairs"].append(
                dict(
                    pattern=" ".join(pattern),
                    good=good,
                    bad=bad,
                    obs=0 if found is None else found[1],
                    covered=False,
                )
            )
            continue
        f, obs0 = found
        row_idx = f._binding[1]
        gv = b.token_project_form(good, d, seed).data[:]
        bv = b.token_project_form(bad, d, seed).data[:]
        tok_vecs = b.tensor((2, d), list(gv) + list(bv), dtype="F32")
        out_fit, out_pass = b.broca_slot_score(
            broca_frames.slot_proto,
            broca_frames.slot_obs,
            broca_frames.slot_tightness,
            [row_idx],
            tok_vecs,
            slots=1,
        )
        fit_g, fit_b = float(out_fit.data[0]), float(out_fit.data[1])
        pass_g, pass_b = bool(out_pass.data[0]), bool(out_pass.data[1])
        rank_ok = fit_g > fit_b
        gate_ok = rank_ok and pass_g and (not pass_b)
        delta = fit_g - fit_b
        bucket["covered"] += 1
        bucket["rank_ok"] += int(rank_ok)
        bucket["gate_ok"] += int(gate_ok)
        bucket["deltas"].append(delta)
        bucket["pairs"].append(
            dict(
                pattern=" ".join(pattern),
                good=good,
                bad=bad,
                obs=obs0,
                covered=True,
                fit_good=round(fit_g, 6),
                fit_bad=round(fit_b, 6),
                pass_good=pass_g,
                pass_bad=pass_b,
                rank_ok=rank_ok,
                gate_ok=gate_ok,
                delta_fit=round(delta, 6),
            )
        )

    summary = {}
    for tier, bucket in tiers.items():
        cov = bucket["covered"]
        summary[f"tier{tier}"] = dict(
            total=bucket["total"],
            covered=cov,
            rank_acc=(bucket["rank_ok"] / cov) if cov else 0.0,
            gate_acc=(bucket["gate_ok"] / cov) if cov else 0.0,
            delta_fit=(sum(bucket["deltas"]) / cov) if cov else 0.0,
            pairs=bucket["pairs"],
        )
    return summary


def _run_five_voice(core):
    rows = []
    adapter = StructuralInputAdapter()
    for sid, text in messages():
        d, line = respond(core, dict(speaker_id=sid, features=adapter.extract(text)))
        rows.append((sid, text, core.field.last_action or d.mode, core.energy, d.prev_delta, line))
    return rows


def _saturation(broca_frames):
    slotted = []
    for f in broca_frames.entries.values():
        if SLOT in f.pattern:
            obs, tight = broca_frames.slot_stats(f.frame_id)
            slotted.append((obs[0], tight[0]))
    slotted.sort(key=lambda x: x[0], reverse=True)
    top50 = slotted[:50]
    return dict(
        active_frames=len(broca_frames),
        slotted_frames=len(slotted),
        median_slot_obs=float(median(x[0] for x in top50)) if top50 else 0.0,
        median_slot_tightness=float(median(x[1] for x in top50)) if top50 else 0.0,
    )


def _interpret(results):
    best = max(results, key=lambda r: (r["cap"], r["slice"]))
    t2 = best["tiers"]["tier2"]
    t3 = best["tiers"]["tier3"]
    if t2["covered"] and t2["rank_acc"] >= 0.8 and t3["rank_acc"] < t2["rank_acc"]:
        return (
            "Tier 2 >= 80% on max slice/cap with drop on Tier 3: "
            "character form_vec reached its natural ceiling; next step can move to "
            "non-text sensors or distributive context vectors."
        )
    return (
        "Tier 2 remains below 80% or under-covered on max slice/cap: "
        "single character n-gram centroid is insufficient; next speech step should add "
        "distributive word context windows over libmara."
    )


def evaluate_book(
    book_text,
    state_path=ROOT / "v19/learned-42.json",
    backend="auto",
    caps=(512, 2048),
    slices=(0.1, 0.5, 1.0),
):
    state_path = Path(state_path)
    cleaned = clean_text(book_text)
    sentences = _split_sentences(cleaned)
    rare_words = _rare_book_words(cleaned, limit=50)
    rare_set = set(rare_words)

    base_core = SocialCore.load(state_path, backend=backend)
    base_rows = _run_five_voice(base_core)
    active_backend = base_core.backend.name

    results = []
    for cap in caps:
        for frac in slices:
            n_sent = max(1, int(round(len(sentences) * frac)))
            slice_text = "\n".join(sentences[:n_sent])
            core = SocialCore.load(state_path, backend=backend)
            if cap > core.scale.broca_cap:
                scale_brain(core, replace(core.scale, broca_cap=cap))
            sha_before = _non_broca_sha256(core)
            report = core.ingest_text(slice_text)
            sha_after = _non_broca_sha256(core)
            probes = evaluate_probes(core.broca_frames)
            sat = _saturation(core.broca_frames)
            sat["pruned"] = report.pruned
            sat["processed"] = report.processed
            sat["accepted"] = report.accepted
            rows = _run_five_voice(core)
            core_match = sum(a[:5] == b[:5] for a, b in zip(base_rows, rows, strict=True))
            replies = [r[-1] for r in rows]
            detached = []
            leaks = []
            for r_i, reply in enumerate(replies):
                for tok in _reply_tokens(reply):
                    if tok in DETACHED_PARTICLES:
                        detached.append(dict(turn=r_i + 1, token=tok, reply=reply))
                    if tok in rare_set:
                        leaks.append(dict(turn=r_i + 1, token=tok, reply=reply))
            results.append(
                dict(
                    cap=cap,
                    slice=frac,
                    sentences=n_sent,
                    sha256_before=sha_before,
                    sha256_after=sha_after,
                    isolation_ok=(sha_before == sha_after),
                    saturation=sat,
                    tiers=probes,
                    core_match=core_match,
                    turns=len(rows),
                    replies=replies,
                    detached_particles=detached,
                    rare_word_leaks=leaks,
                )
            )

    return dict(
        backend=active_backend,
        state=str(state_path),
        caps=list(caps),
        slices=list(slices),
        total_sentences=len(sentences),
        rare_words=rare_words,
        interpretation=_interpret(results),
        runs=results,
    )


def render_markdown(data):
    lines = [
        "# V25.1 — Оценка BrocaSlotProfiles на книге",
        "",
        f"- Backend: `{data['backend']}`",
        f"- State: `{data['state']}`",
        f"- Sentences: `{data['total_sentences']}`",
        "",
        "## Сводная матрица (Tier 1–3)",
        "",
        "| cap | slice | frames | pruned | med_obs | med_tight | T1 cov/rank/gate/Δ | T2 cov/rank/gate/Δ | T3 cov/rank/gate/Δ | core | iso | detached | leaks |",
        "|---:|---:|---:|---:|---:|---:|---|---|---|---:|:---:|---:|---:|",
    ]
    for r in data["runs"]:
        sat = r["saturation"]
        t_cells = []
        for k in ("tier1", "tier2", "tier3"):
            t = r["tiers"][k]
            t_cells.append(f"{t['covered']}/{t['total']} {t['rank_acc']:.2f}/{t['gate_acc']:.2f}/{t['delta_fit']:+.3f}")
        lines.append(
            f"| {r['cap']} | {r['slice']:.1f} | {sat['active_frames']} | {sat['pruned']} | "
            f"{sat['median_slot_obs']:.1f} | {sat['median_slot_tightness']:.3f} | "
            f"{' | '.join(t_cells)} | {r['core_match']}/{r['turns']} | "
            f"{'OK' if r['isolation_ok'] else 'FAIL'} | {len(r['detached_particles'])} | {len(r['rare_word_leaks'])} |"
        )
    lines.extend(["", "## Интерпретация", "", data["interpretation"], ""])
    last = data["runs"][-1]
    lines.extend(["## Ответы (последний прогон)", ""])
    for idx, reply in enumerate(last["replies"], 1):
        lines.append(f"{idx}. {reply or '—'}")
    lines.append("")
    return "\n".join(lines)


def write_reports(data, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_markdown(data), encoding="utf-8")
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path, json_path


def main():
    parser = argparse.ArgumentParser(description="Evaluate BrocaSlotProfiles on a UTF-8 book")
    parser.add_argument("--book", type=Path)
    parser.add_argument("--state", type=Path, default=ROOT / "v19/learned-42.json")
    parser.add_argument("--backend", choices=("auto", "py", "cpp"), default="auto")
    parser.add_argument("--caps", default="512,2048")
    parser.add_argument("--slices", default="0.1,0.5,1.0")
    parser.add_argument("--out", type=Path, default=Path("report_v25_1.md"))
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.book is not None:
        text = args.book.read_text(encoding="utf-8-sig")
    elif args.selftest:
        text = MINI_CORPUS
    else:
        parser.error("Specify --book <path> or --selftest")

    caps = tuple(int(x.strip()) for x in args.caps.split(",") if x.strip())
    slices = tuple(float(x.strip()) for x in args.slices.split(",") if x.strip())
    data = evaluate_book(text, state_path=args.state, backend=args.backend, caps=caps, slices=slices)
    md_path, json_path = write_reports(data, args.out)
    print(f"[eval_broca_book] wrote {md_path} and {json_path}")


if __name__ == "__main__":
    main()

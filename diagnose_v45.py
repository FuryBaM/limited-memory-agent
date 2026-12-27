"""CPU-only measurements of unaided external sequence learning."""
import json
from pathlib import Path
from random import Random
from diagnose_v44 import benchmark, make_core
from mara.dialogue45 import Core45


def fresh():
    return make_core(Core45)


class NoHistory(Core45):
    context_enabled = False


def episodes(cls, words, seed, gap=0):
    # Separate episodes by the existing idle lifetime. Score before showing
    # the continuation. The two worlds use exactly the same event order.
    a, b, cue, left, right, filler = words
    core = make_core(cls)
    rng = Random(seed)
    samples = []
    for run in range(5):
        pairs = [(a, left), (b, right)]
        rng.shuffle(pairs)
        for x, y in pairs:
            for _ in range(6):
                core.tick_idle()
            core.hear(x)
            for _ in range(gap):
                core.hear(filler)
            prediction = core.hear(cue)
            observed = core.hear(y)
            samples.append(dict(run=run, context=x, cue=cue, expected=y, actual=prediction.text,
                                source=prediction.source, correct=prediction.text == y,
                                surprise=observed.measurements[-1].surprise if observed.measurements else None))
    return samples


def trial(cls, words, gap):
    rows = [row for seed in range(145, 149) for row in episodes(cls, words, seed, gap) if row["run"] >= 2]
    return dict(correct=sum(r["correct"] for r in rows), total=len(rows),
                silent=sum(not r["actual"] for r in rows), examples=rows[:2])


def evaluate():
    worlds = {"ru": ["дом", "лес", "звук", "лай", "шум", "пауза"],
              "invented": ["мэв", "рэн", "шив", "фом", "люп", "дэр"]}
    results = {}
    for name, words in worlds.items():
        results[name] = {str(gap): {cls.__name__: trial(cls, words, gap)
                                    for cls in (NoHistory, Core45)} for gap in (0, 1, 2, 3)}
    return dict(version=45, transfer=benchmark(Core45), context=results,
                seeds=list(range(145, 149)), warmup_rounds=2)


if __name__ == "__main__":
    Path("mara_v45.json").write_text(json.dumps(evaluate(), ensure_ascii=False, indent=2,
                                                  allow_nan=False), encoding="utf-8")

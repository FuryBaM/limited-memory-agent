"""Online gap sweep and competing stimuli, without weights or a language model."""
import json
from pathlib import Path

from diagnose_v44 import benchmark, make_core
from diagnose_v45 import Core45, trial
from mara.dialogue46 import Core46, LIVE
from mara.field import digest
from mara.sequence import normalize


def fresh():
    return make_core(Core46)


def event(core, text, sid="A"):
    key = "x" + digest(normalize(text))
    return next((r for r in core.associative.semantic.rows
                 if (r.speaker, r.role, r.cue) == (sid, LIVE, key)), None)


def pressure(repetitions):
    core = fresh()
    for _ in range(repetitions):
        core.hear("сигнал")
    samples = []
    layer = core.associative
    for i in range(65):
        if i in (0, 3, 6, 12, 20, 32, 48, 64):
            row = event(core, "сигнал")
            samples.append(dict(turn=i, activation=row.activation if row else None,
                                strength=row.strength if row else None,
                                slots=len(layer.semantic.rows), total=len(layer)))
        if i < 64:
            core.hear(f"фрагмент {i}")
    return dict(limit=layer.capacity, semantic_limit=layer.capacity//2, samples=samples)


def evaluate():
    worlds = {"ru": ["дом", "лес", "звук", "лай", "шум", "пауза"],
              "invented": ["мэв", "рэн", "шив", "фом", "люп", "дэр"]}
    context = {}
    for name, words in worlds.items():
        context[name] = {}
        for gap in (0, 3, 6, 12, 20):
            context[name][str(gap)] = {cls.__name__: trial(cls, words, gap)
                                       for cls in (Core45, Core46)}
    return dict(version=46, context=context, seeds=list(range(145, 149)), warmup_rounds=2,
                transfer=benchmark(Core46), pressure={str(n): pressure(n) for n in (1, 6)})


if __name__ == "__main__":
    Path("mara_v46.json").write_text(json.dumps(evaluate(), ensure_ascii=False, indent=2,
                                                 allow_nan=False), encoding="utf-8")

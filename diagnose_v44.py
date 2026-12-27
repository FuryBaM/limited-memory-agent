"""Compare online predictions. Targets never enter hear() during scoring."""
import json
from dataclasses import asdict
from random import Random
from pathlib import Path
from diagnose_v42 import CASES, COLORS, fresh as make_core, randomized, session
from mara.dialogue43 import Core43
from mara.dialogue44 import Core44


def fresh():
    return make_core(Core44)


def permutations(cls, seed=441, count=32):
    rng = Random(seed)
    hits = silent = 0
    for _ in range(count):
        words = ["".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя", k=6)) for _ in range(12)]
        order = rng.sample(range(3), 3)

        def pair(bits):
            x = [words[2*i+b] for i,b in enumerate(bits)]
            y = [words[6+2*i+b] for i,b in enumerate(bits)]
            return " ".join(x), " ".join(y[i] for i in order)

        examples = [pair(bits) for bits in ((0,0,0), (1,0,0), (0,1,0), (0,0,1))]
        rng.shuffle(examples)
        query, target = pair((1,1,1))
        turn = session(cls, [s for example in examples for s in example]+[query])[-1]
        hits += turn["text"] == target
        silent += not turn["text"]
    return dict(correct=hits, silent=silent, total=count, seed=seed)


def benchmark(cls):
    cases = {}
    for key, prompts, target in CASES:
        turn = session(cls, prompts)[-1]
        cases[key] = dict(actual=turn["text"], expected=target, source=turn["source"],
                          passed=turn["text"] == target)
    return dict(cases=cases, randomized=randomized(cls), permutations=permutations(cls))


def corrections(prefix):
    core = fresh()
    for _ in range(10):
        core.hear("Тебя зовут Мара.")
    history = []
    for i in range(7):
        question = core.hear("Как тебя зовут?")
        history.append(dict(repeats=i, answer=question.text, **asdict(question.measurements[0])))
        if i < 6:
            core.hear(prefix + "тебя зовут Алиса.")
    return history


def evaluate():
    return dict(version=44, v43=benchmark(Core43), v44=benchmark(Core44),
                corrections={p: corrections(p) for p in ("", "Теперь ", "Нет, ", "Исправление ")},
                prediction={s: session(Core44, COLORS+[s])[-1]["measurements"][0]
                            for s in ("лазурный куб", "тень ветра")})


if __name__ == "__main__":
    Path("mara_v44.json").write_text(json.dumps(evaluate(), ensure_ascii=False,
                                                  allow_nan=False, indent=2), encoding="utf-8")

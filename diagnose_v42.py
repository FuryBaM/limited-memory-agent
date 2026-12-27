"""Online observations only. Expectations are used strictly after a session."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from mara.dialogue41 import Core41
from mara.dialogue42 import Core42
from mara.metabolism import MetabolicConfig


def fresh(cls=Core42):
    return cls(seed=42, backend="py", regen=.12,
               metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


COLORS = ["красный круг", "алый шар", "синий круг", "лазурный шар",
          "красный квадрат", "алый куб", "синий квадрат"]
CASES = [
    ("punctuation", ["Тук-тук", "Кто там?", "ТУК-ТУК!"], "Кто там?"),
    ("inflection", ["звёздная карта", "Открой атлас", "звёздные карты"], "Открой атлас"),
    ("order", ["синий квадрат", "лазурный куб", "квадрат синий"], ""),
    ("context", ["Дверь", "Тук-тук", "Кто там?", "Дверь", "Кто-нибудь дома?",
                 "Кто-нибудь дома?"], "Кто там?"),
    ("lexical", ["стук рядом", "звонок", "шорох рядом", "звонок",
                 "стук снаружи", "Кто там?", "шорох снаружи"], "Кто там?"),
    ("unseen", ["Тук-тук", "Кто там?", "Кто-нибудь дома?"], ""),
    ("compose", COLORS, "лазурный куб"),
    ("missing", COLORS[:2] + COLORS[4:], ""),
    ("novel", ["зета нир", "кира лов", "зета сом", "кира рад", "фло нир", "тора лов",
               "фло сом"], "тора рад"),
    ("self", ["Как тебя зовут?", "Тебя зовут Мара.", "Как тебя зовут?"], "Мара"),
    ("transfer", ["Тебя зовут Мара.", "Скажи своё имя.", "Мара.", "Меня зовут Андрей.",
                  "Скажи моё имя."], "Андрей"),
]


def session(cls, prompts):
    core = fresh(cls)
    return [dict(prompt=text, **asdict(core.hear(text))) for text in prompts]


def randomized(cls, count=32):
    from random import Random
    rng = Random(4200)
    hits = 0
    for _ in range(count):
        a, b, c, d, e, f, g, h = [
            "".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя", k=6)) for _ in range(8)]
        examples = [(f"{a} {c}", f"{e} {g}"), (f"{b} {c}", f"{f} {g}"), (f"{a} {d}", f"{e} {h}")]
        rng.shuffle(examples)
        inputs = [text for pair in examples for text in pair] + [f"{b} {d}"]
        hits += session(cls, inputs)[-1]["text"] == f"{f} {h}"
    return dict(seed=4200, correct=hits, total=count)


def evaluate():
    report = dict(version=42)
    for key, cls in (("v41", Core41), ("v42", Core42)):
        trials = []
        for name, prompts, expected in CASES:
            rows = session(cls, prompts)
            trials.append(dict(name=name, turns=rows, expected=expected,
                               passed=rows[-1]["text"] == expected))
        repeats = session(cls, ["Тук-тук", "Кто там?"] + ["Тук-тук"]*100)[2:]
        forecast = session(cls, ["Сигнал", "Волны шумят"]*6 + ["Сигнал", "Ветер дует"])
        report[key] = dict(randomized=randomized(cls), trials=trials, correct=sum(t["passed"] for t in trials),
                           repeats=dict(Counter(r["text"] for r in repeats)), forecast=forecast)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("mara_v42.json"))
    report = evaluate()
    parser.parse_args().out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding="utf-8")
    for key in ("v41", "v42"):
        print(key, report[key]["correct"], report[key]["repeats"])

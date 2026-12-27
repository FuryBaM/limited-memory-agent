"""Matched live-dialogue probes with and without cross-turn bindings."""
from pathlib import Path
from tempfile import TemporaryDirectory
from diagnose_v37 import main, audit
from mara import SocialCore
from mara.dialogue35 import fresh35
from mara.dialogue38 import chat38

SCENARIOS = [
    ("dog", ["У меня есть собака.", "Барсик.", "Он любит плавать.", "Что любит моя собака?"],
     "Барсик любит плавать."),
    ("cat", ["У меня есть кошка.", "Марта.", "Она умеет прыгать.", "Что умеет моя кошка?"],
     "Марта умеет прыгать."),
    ("new_verb", ["У меня есть робот.", "Вектор.", "Он изучает звёзды.", "Что изучает мой робот?"],
     "Вектор изучает звёзды."),
    ("conflict_a", ["Синий ключ хранит Вера.", "Синий ключ хранит Лада.", "Вера.",
                    "Кто хранит синий ключ?"], "Хранитель — Вера."),
    ("conflict_b", ["Синий ключ хранит Вера.", "Синий ключ хранит Лада.", "Лада.",
                    "Кто хранит синий ключ?"], "Хранитель — Лада."),
    ("missing", ["Кто хранит белый зонт?", "Нина.", "Кто хранит белый зонт?"], "Хранитель — Нина."),
    ("resume", ["Нина живёт в Томске.", "В каком городе живёт хранитель белого зонта?", "Нина."],
     "Город, где живёт Нина, — Томск."),
    ("restart", ["У меня есть собака.", "Рекс.", "Он любит бегать.", "Что любит моя собака?"],
     "Рекс любит бегать."),
]


def trial(case, bridge, adapter, context, *, chat=chat38):
    name, prompts, expected = case
    core = fresh35()
    rows = []
    for i, prompt in enumerate(prompts):
        if name == "restart" and i in (1, 2):
            with TemporaryDirectory() as td:
                path = Path(td) / "state.json"
                core.save(path)
                core = SocialCore.load(path, backend="py")
        d, plan, speech, error = chat(core, bridge, adapter, "Я", prompt, context=context)
        frame = core.memory.working.get("Я")
        rows.append(dict(prompt=prompt, intent=d.intent, mode=d.mode, role=plan.role if plan else None,
                         source=speech.source, text=speech.text, prediction_error=error,
                         pending=bool(frame and frame.role), focus=bool(frame and frame.focus),
                         energy=core.energy, used=core.memory.used))
    final = rows[-1]
    return dict(name=name, turns=rows, expected=expected, peak=core.memory.peak,
                correct=final["text"] == expected,
                before_repair=final["source"] in ("generated", "pointer") and final["text"] == expected)


def evaluate(bridge=None, adapter=None):
    report = {"gate": audit(adapter)}
    for key, enabled in (("working", True), ("disabled", False)):
        trials = [trial(case, bridge, adapter, enabled) for case in SCENARIOS]
        scores = dict(total=len(trials), correct=sum(t["correct"] for t in trials),
                      repairs_all_turns=sum(r["source"] == "repair" for t in trials for r in t["turns"]),
                      before_repair=sum(t["before_repair"] for t in trials),
                      peak=max(t["peak"] for t in trials))
        report[key] = dict(scores=scores, trials=trials)
        print(key, scores, flush=True)
    return report


if __name__ == "__main__":
    main(version=38, benchmark=evaluate)

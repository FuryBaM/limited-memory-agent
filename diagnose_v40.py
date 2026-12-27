"""Paired worlds. Labels stay in the evaluator, never in the dialogue API."""
from diagnose_v37 import main
from types import SimpleNamespace
from mara.semantic import SemanticMemory, Recall, Meaning
from mara.dialogue35 import fresh35
from mara.dialogue40 import chat40, express

LESSON = ["Как тебя зовут?", "Тебя зовут Мара.", "Как тебя зовут?",
          "Скажи своё имя.", "Мара.", "Меня зовут Андрей.", "Скажи моё имя.",
          "Скажи своё имя.", "Как меня зовут?"]

CASES = [
    ("first_contact", LESSON, {0: None, 2: "Мара", 3: None, 6: "Андрей", 7: "Мара", 8: "Андрей"}),
    ("swap", ["Меня зовут Мара.", "Тебя зовут Андрей.", "Как меня зовут?", "Как тебя зовут?"],
     {2: "Мара", 3: "Андрей"}),
    ("contrast", ["Я Лея, а ты Вир.", "Кто ты?", "Кто я?"], {1: "Вир", 2: "Лея"}),
    ("action", ["Ты изучаешь звёзды.", "Я изучаю реки.", "Что я изучаю?", "Что ты изучаешь?"],
     {2: "реки", 3: "звёзды"}),
    ("novel", ["Твой норин лазурь.", "Твой фелир лазурь.", "Мой норин янтарь.", "Какой мой фелир?"],
     {3: "янтарь"}),
    ("no_overlap", ["Твой норин лазурь.", "Мой норин янтарь.", "Какой мой фелир?"], {2: None}),
    ("negative", ["Твой норин лазурь.", "Твой фелир опал.", "Мой норин янтарь.", "Какой мой фелир?"],
     {3: None}),
    ("correction", ["Тебя зовут Ива.", "Нет, тебя зовут Эра.", "Как тебя зовут?"], {2: "Эра"}),
    ("conflict", ["Твой цвет синий.", "Твой цвет белый.", "Какой твой цвет?"], {2: None}),
]


class NoWriteMemory(SemanticMemory):
    """Control: same questions and decisions, but no lasting semantic updates."""
    def learn(self, sid, meaning, trust, layer):
        return Recall()


def audit(adapter):
    core = fresh35()
    recall = Recall("Секрет", 1., (("exp:тест", "@recipient", (("Секрет", 1.),)),))
    rows = []
    for mode, intent in (("ACT", "reply"), ("ACT", "refuse"), ("ACT", "pushback"),
                         ("ACT", "brush_off"), ("PROBE", "probe"),
                         ("SILENCE", "none"), ("QUARANTINE", "none")):
        d = SimpleNamespace(mode=mode, intent=intent, allow_speech=mode in ("ACT", "PROBE"))
        plan, speech = express(core, "A", d, recall, Meaning(), None, adapter)
        if intent == "reply":
            ok = speech.text == "Секрет."
        elif not d.allow_speech:
            ok = plan is None and not speech.text
        else:
            ok = plan.role == intent and not plan.answer and "Секрет" not in speech.text
        rows.append(dict(mode=mode, intent=intent, passed=ok))
    return rows


def evaluate(bridge=None, adapter=None):
    report = {"gate": audit(adapter)}
    for mode in ("working", "disabled"):
        trials = []
        for name, prompts, checks in CASES:
            core = fresh35()
            if mode == "disabled":
                core.associative.semantic = NoWriteMemory()
            turns = []
            for i, prompt in enumerate(prompts):
                d, plan, speech, error = chat40(core, bridge, adapter, "A", prompt)
                row = dict(prompt=prompt, mode=d.mode, intent=d.intent, role=plan.role if plan else None,
                           source=speech.source, text=speech.text, error=error,
                           confidence=getattr(plan, "confidence", None))
                if i in checks:
                    target = checks[i]
                    row["expected"] = target
                    row["passed"] = (row["role"] in ("unknown", "curious", "conflict") if target is None
                                     else speech.source == "memory_copy" and speech.text == target + ".")
                turns.append(row)
            trials.append(dict(name=name, turns=turns, correct=all(r.get("passed", True) for r in turns),
                               semantic_slots=len(core.associative.semantic.rows)))
        rows = [r for t in trials for r in t["turns"] if "passed" in r]
        answers = [r for r in rows if r["expected"] is not None]
        gaps = [r for r in rows if r["expected"] is None]
        scores = dict(correct=sum(t["correct"] for t in trials), total=len(trials),
                      recalled=sum(r["passed"] for r in answers), recall_total=len(answers),
                      abstained=sum(r["passed"] for r in gaps), unknown_total=len(gaps))
        report[mode] = dict(trials=trials, scores=scores)
        print(mode, scores, flush=True)
    return report


if __name__ == "__main__":
    main(version=40, benchmark=evaluate)

"""Paired tests. Each trial uses a single continuous speaker session."""
from diagnose_v37 import main, audit
from diagnose_v38 import SCENARIOS, trial
from mara.dialogue39 import chat39

DOG = SCENARIOS[0][1]
PAIR = DOG[:3] + ["А ещё у меня есть кот.", "Мурзик.", "Он любит спать.",
                  DOG[-1], "Что любит мой кот?"]
CONTINUOUS = [
    ("pair", PAIR, "Мурзик любит спать."),
    ("repeat", DOG + PAIR, "Мурзик любит спать."),
    ("switch", PAIR[:6] + ["Барсик.", "Он ценит тишину.", "Что ценит моя собака?"],
     "Барсик ценит тишину."),
    ("novel", ["У меня есть лумик.", "Вир.", "Он зорбит кварц.", "Что зорбит мой лумик?"],
     "Вир зорбит кварц."),
]


def evaluate(bridge=None, adapter=None):
    report = {"gate": audit(adapter)}
    for key, enabled in (("working", True), ("disabled", False)):
        trials = []
        for case in SCENARIOS + CONTINUOUS:
            t = trial(case, bridge, adapter, enabled, chat=chat39)
            turns = t["turns"]
            checks = {-1: case[2]}
            if case[0] in ("pair", "repeat"):
                checks[-2] = SCENARIOS[0][2]
            if case[0] == "repeat":
                checks[3] = SCENARIOS[0][2]
            t["correct"] = all(turns[i]["text"] == target for i, target in checks.items())
            t["before_repair"] = t["correct"] and all(
                turns[i]["source"] in ("generated", "pointer") for i in checks)
            trials.append(t)
        rows = [r for t in trials for r in t["turns"]]
        scores = dict(total=len(trials), correct=sum(t["correct"] for t in trials),
                      repairs_all_turns=sum(r["source"] == "repair" for r in rows),
                      neutral_pushbacks=sum(r["intent"] == "pushback" for r in rows),
                      before_repair=sum(t["before_repair"] for t in trials),
                      peak=max(t["peak"] for t in trials))
        report[key] = dict(scores=scores, trials=trials)
        print(key, scores, flush=True)
    return report


if __name__ == "__main__":
    main(version=39, benchmark=evaluate)

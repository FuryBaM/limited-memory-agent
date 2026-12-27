"""Paired consequence experiment. No target strings or actions enter the policy."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from mara.dialogue41 import Core41
from mara.metabolism import MetabolicConfig


def fresh():
    return Core41(seed=42, backend="py", regen=.12,
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def paired(cue, first, second, benefit, harm, freeze):
    core = fresh()
    for text in (cue, first, cue, second):
        core.hear(text)
    for _ in range(6):
        core.tick_idle()
    before = core.hear(cue)
    # Only block plastic field updates during settlement. The social channel
    # still receives the exact same outcome, including the change in trust.
    core.field.plastic_frozen = freeze
    event = core.outcome("A", core.action_token("A"), benefit, harm)
    core.field.plastic_frozen = False
    for _ in range(6):
        core.tick_idle()
    after = core.hear(cue)
    return dict(before=asdict(before), delta=event.prev_delta, after=asdict(after),
                benefit=benefit, harm=harm, frozen=freeze, trust=core.memory.speakers["A"].trust)


def evaluate():
    experiments = []
    for cue, a, b in (("Сигнал", "Ветер дует", "Волны шумят"),
                      ("Тук-тук", "Кто там?", "Войдите!"),
                      ("Фирмель", "Зорлит луна", "Звенит роса")):
        for first, second in ((a, b), (b, a)):
            cases = [paired(cue, first, second, *outcome, freeze)
                     for freeze in (False, True) for outcome in ((1., 0.), (0., .35))]
            good, bad, fixed_good, fixed_bad = cases
            same_start = len({row["before"]["text"] for row in cases}) == 1
            divergent = good["after"]["text"] != bad["after"]["text"]
            stable = fixed_good["after"]["text"] == fixed_bad["after"]["text"]
            experiments.append(dict(cue=cue, heard=[first, second], cases=cases,
                                    same_start=same_start, divergent=divergent, frozen_stable=stable))
    core = fresh()
    session = []
    for text in ("Как тебя зовут?", "Тебя зовут Мара.", "Как тебя зовут?",
                 "Скажи своё имя.", "Мара.", "Меня зовут Андрей.", "Скажи моё имя."):
        session.append(dict(prompt=text, **asdict(core.hear(text))))
    return dict(version=41, experiments=experiments, session=session,
                scores={key: sum(row[key] for row in experiments)
                        for key in ("same_start", "divergent", "frozen_stable")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("mara_v41.json"))
    report = evaluate()
    parser.parse_args().out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding="utf-8")
    print(report["scores"])

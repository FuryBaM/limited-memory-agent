"""Online prequential measurements. Only inputs and subsequent observations."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from runpy import run_path
from mara.dialogue43 import Core43
from mara.expectation import Kernel, Memory
from mara.metabolism import MetabolicConfig


def fresh():
    return Core43(seed=42, backend="py", regen=.12,
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def dialogue(lines):
    core = fresh()
    return [dict(prompt=line, **asdict(core.hear(line))) for line in lines]


def evaluate():
    repeated = ["Тебя зовут Мара."] * 10
    facts = dialogue(repeated + ["Как тебя зовут?", "Тебя зовут Алиса.", "Как тебя зовут?",
                                 "Теперь тебя зовут Алиса.", "Как тебя зовут?"])
    sequence = dialogue(["Сигнал", "Волны шумят"]*6 + ["Сигнал", "Ветер дует"])
    core = fresh()
    stages = []
    for phase, target in (("A1", 1.), ("B", -1.), ("A2", 1.)):
        for i in range(10):
            f, change = core.sense("sensor", [1., 0.], [target])
            stages.append(dict(phase=phase, step=i, predicted=f.prediction[0] if f.prediction else None,
                               familiarity=f.familiarity, confidence=f.confidence,
                               surprise=change.surprise, eta=change.eta))
    similarity = []
    for x in ([1.,0.], [.95,.31], [.7,.714], [0.,1.]):
        f, _ = core.sense("sensor", x)
        similarity.append(dict(cosine=f.x[0], familiarity=f.familiarity, confidence=f.confidence))
    kernel = Kernel()
    rivalry = {}
    for label, y in (("agreement", 1.), ("conflict", -1.)):
        f = kernel.expect([1.], [Memory((1.,), (v,), 1., 8.) for v in (1., y)])
        rivalry[label] = asdict(f)
    # Older Kaggle launchers reload mara but leave diagnose_v42 cached.
    # Bind the comparison helpers to this checkout and this class generation.
    baseline = run_path(str(Path(__file__).with_name("diagnose_v42.py")))
    transfer = {name: baseline["session"](Core43, prompts)[-1]["text"] == expected
                for name, prompts, expected in baseline["CASES"]}
    return dict(version=43, constants=asdict(kernel), facts=facts, sequence=sequence,
                transfer=transfer, randomized=baseline["randomized"](Core43),
                stages=stages, similarity=similarity, rivalry=rivalry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("mara_v43.json"))
    report = evaluate()
    parser.parse_args().out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding="utf-8")
    for row in report["stages"]:
        if row["step"] in (0, 1, 9):
            print(row)

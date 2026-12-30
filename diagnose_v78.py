"""Paired controls for elapsed time, metabolic costs and context propagation."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from diagnose_v77 import ACTIONS, samples
from mara.dialogue78 import Core78
from mara.language78 import SpreadingLanguage
from mara.metabolism import MetabolicConfig


def fresh(seed=42, **kw):
    return Core78(seed=seed, backend="py", precision="int4_sr",
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045), **kw)


def chain(seed, reverse=False, broken=False):
    rng = Random(seed+7800)
    verbs = list(ACTIONS)
    rng.shuffle(verbs)
    name, inflected = rng.choice([("Барсик","Барсику"), ("Феликс","Феликсу"),
                                  ("Артур","Артуру"), ("Денис","Денису")])
    facts = [f"{name} любит {verbs[0]}.", f"{name} умеет {verbs[1]}."]
    examples = []
    for i, (a, b) in enumerate((("любит","нравится"), ("умеет","может"))):
        actor = ("Реми","Джесси")[i]
        other = ("Тони","Сэмми")[i]
        end = ("по душе","под силу")[i ^ reverse]
        examples += [f"{actor} {a} {verbs[2+i]}.", f"{actor} {b} {verbs[2+i]}.",
                     f"{other} {b} {verbs[4+i]}.", f"{other} {end} {verbs[4+i+2*broken]}."]
    lines = facts + examples
    rng.shuffle(lines)
    questions = [(f"Что {phrase} {inflected}?", verbs[i ^ reverse])
                 for i, phrase in enumerate(("по душе","под силу"))]
    return lines, questions


def probe(seed, capacity=24, **options):
    layer = SpreadingLanguage()
    layer.trace_capacity = capacity
    lines, questions = chain(seed, **options)
    for line in lines:
        layer.learn(line)
    results = []
    for question, expected in questions:
        words = []
        for depth in range(4):
            layer.hops = depth
            words.append(layer.recall(question)[0])
        results.append(dict(question=question, expected=expected, by_depth=words,
                            unknown=layer.recall(question.replace(question.split()[-1], "Зумбо?"))[0]))
    return dict(lines=lines, results=results)


def paced(seed, pause):
    examples, facts, questions = samples(seed)
    core = fresh(seed)
    history = []
    for line in examples+facts:
        before = core.energy
        turn = core.hear(line)
        bill = core.metabolism.last
        history.append(dict(text=line, energy=before, after=core.energy, said=turn.text,
                            dw=bill.delta_w, language=bill.dw_language,
                            local=core.language_change[0], context=core.language_change[1],
                            plastic=bill.plastic_burn, total=bill.total_cost))
        core.advance(pause)
    turns = []
    peak = core.memory.peak
    with TemporaryDirectory() as td:
        path = Path(td)/"state.json"
        core.save(path)
        for q in questions:
            branch = Core78.load(path, backend="py")
            text = q["transfer"]
            prediction = branch.language.recall(text)[0]
            turn = branch.hear(text)
            turns.append(dict(question=text, expected=q["action"], prediction=prediction,
                              answer=turn.text, source=turn.source))
            peak = max(peak, branch.memory.peak)
    return dict(pause=pause, energy=core.energy, history=history, turns=turns, peak=peak)


def evaluate(seeds=range(20), pauses=(0, 1, 5)):
    runs = []
    for seed in seeds:
        runs.append(dict(seed=seed, intact=probe(seed), small=probe(seed, 16), reverse=probe(seed, reverse=True),
                         broken=probe(seed, broken=True), paced=[paced(seed, p) for p in pauses]))
        print("V78", len(runs), flush=True)
    chains = {}
    for key in ("intact", "small", "reverse", "broken"):
        rows = [q for run in runs for q in run[key]["results"]]
        chains[key] = dict(total=len(rows), correct=[sum(q["by_depth"][n] == q["expected"]
                           for q in rows) for n in range(4)],
                           unknown_emissions=sum(bool(q["unknown"]) for q in rows),
                           emissions=sum(bool(q["by_depth"][-1]) for q in rows))
    summary = []
    for i, pause in enumerate(pauses):
        group = [r["paced"][i] for r in runs]
        turns = [t for g in group for t in g["turns"]]
        summary.append(dict(seconds=pause, total=len(turns), energy=mean(g["energy"] for g in group),
                            peak=max(g["peak"] for g in group),
                            language_dw=mean(h["language"] for g in group for h in g["history"]),
                            predicted=sum(t["prediction"] == t["expected"] for t in turns),
                            correct=sum(t["answer"] == t["expected"] for t in turns),
                            silent=sum(not t["answer"] for t in turns)))
    return dict(version=78, chains=chains, pacing=summary, runs=runs)


if __name__ == "__main__":
    Path("mara_v78.json").write_text(json.dumps(evaluate(), ensure_ascii=False, allow_nan=False),
                                     encoding="utf8")

"""Matched post-rest ablation. Only the experiment knows which outcome follows."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from diagnose_v49 import status, evidence
from mara.dialogue51 import Core51, transitions
from mara.metabolism import MetabolicConfig


def fresh(seed=42):
    return Core51(seed=seed, backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def trial(path, cue, target, rival, erase):
    c = Core51.load(path, backend="py")
    if erase:
        for r in transitions(c.associative):
            r.hypothesis = ()
    curve = []
    for seen in range(7):
        guesses = c.hypotheses(cue)
        strength = sum(r.strength for r in transitions(c.associative)
                       if r.cue == cue and r.value == target)
        energy = c.energy
        turn = c.hear(cue)
        point = dict(seen=seen, answer=turn.text, source=turn.source, strength=strength,
                     correct=turn.text == target, guess=guesses.get(rival, 0.), energy=energy)
        curve.append(point)
        if seen < 6:
            outcome = c.hear(target)
            point["error"] = outcome.measurements[-1].surprise
            point["after"] = c.hypotheses(cue).get(rival, 0.)
            c.advance(7)
    return curve


def pair(seed, path):
    rng = Random(seed)
    words = ["".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя", k=6)) for _ in range(6)]
    a, b, mid, end, other, lure = words
    c = fresh(seed)
    for w in (other, lure):
        c.hear(w)
    c.advance(7)
    for w in (a, b, mid, end):
        c.hear(w)
    before = evidence(c), len(c.associative), c.memory.clock
    cost = 0.
    series = []
    for i in range(800):
        c.advance(.1)
        cost += c.hypothesis_cost
        if i % 10 == 9:
            h = c.hypotheses(a)
            series.append([h.get(w, 0.) for w in (mid, end, lure)])
    if before != (evidence(c), len(c.associative), c.memory.clock):
        raise AssertionError("rest changed observations")
    c.save(path)
    cases = {case: {arm: trial(path, a, target, mid if case == "near" else end, arm == "erase")
                    for arm in ("keep", "erase")}
             for case, target in (("near", mid), ("confirm", end), ("refute", lure))}
    return dict(seed=seed, words=words, cost=cost, energy=c.energy, series=series, cases=cases)


def evaluate(seeds=range(5100, 5116)):
    with TemporaryDirectory() as folder:
        pairs = [pair(seed, Path(folder)/"rest.json") for seed in seeds]
    summary = {}
    for case in ("near", "confirm", "refute"):
        summary[case] = {}
        for arm in ("keep", "erase"):
            curves = [p["cases"][case][arm] for p in pairs]
            summary[case][arm] = {k: [mean(t[k] for t in step) for step in zip(*curves) if k in step[0]]
                                  for k in ("correct", "error", "strength", "guess", "after")}
            first = [next((t["seen"] for t in curve if t["correct"]), None) for curve in curves]
            summary[case][arm]["first"] = first
            summary[case][arm]["silent"] = [sum(not t["answer"] for t in step) for step in zip(*curves)]
    return dict(version=51, pairs=pairs, summary=summary, cost=mean(p["cost"] for p in pairs),
                rest=[[mean(axis) for axis in zip(*step)] for step in zip(*(p["series"] for p in pairs))])


if __name__ == "__main__":
    report = evaluate()
    Path("mara_v51.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(report["summary"])

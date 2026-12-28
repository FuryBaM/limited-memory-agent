"""Replay of V51 and a reversal with the same initial physiological state."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from diagnose_v49 import status, evidence
from mara.dialogue51 import Core51, transitions
from mara.dialogue52 import Core52
from mara.inhibition import load
from mara.metabolism import MetabolicConfig


def fresh(seed=42):
    return Core52(seed=seed, backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def measure(c, a, end):
    field = c.event_type(c, "A", a)
    x = field.encode(a)
    # Only the original terminal transition can carry the initial shortcut.
    row = next(r for r in field.rows if r.value == end)
    raw = Core51.event_type.guesses(field, a)
    guesses = field.guesses(a)
    return dict(excitation=raw.get(end, 0.), activity=guesses.get(end, 0.),
                inhibition=load(row.inhibition, x), energy=c.energy,
                depth=c.chemistry.sleep_depth)


def trial(c, a, end, targets):
    curve = []
    for target in targets:
        point = measure(c, a, end)
        reply = c.hear(a)
        outcome = c.hear(target)
        after = measure(c, a, end)
        point.update(target=target, answer=reply.text, correct=reply.text == target,
                     silent=not reply.text, error=outcome.measurements[-1].surprise,
                     after=after["activity"], after_i=after["inhibition"])
        before = evidence(c), len(c.associative), c.memory.clock
        c.advance(7)
        if before != (evidence(c), len(c.associative), c.memory.clock):
            raise AssertionError("observations changed in silence")
        curve.append(point)
    curve.append(measure(c, a, end))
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
    c.advance(80)
    c.save(path)
    cases = {}
    for case, targets in (("reverse", [lure]*6+[end]*6), ("stable", [end]*12)):
        cases[case] = {arm: trial(cls.load(path, backend="py"), a, end, targets)
                       for arm, cls in (("v51", Core51), ("v52", Core52))}
    return dict(seed=seed, words=words, cases=cases)


def evaluate(seeds=range(5100, 5116)):
    with TemporaryDirectory() as folder:
        pairs = [pair(seed, Path(folder)/"rest.json") for seed in seeds]
    summary = {}
    for case in ("reverse", "stable"):
        summary[case] = {}
        for arm in ("v51", "v52"):
            curves = [p["cases"][case][arm] for p in pairs]
            summary[case][arm] = {
                key: [mean(t[key] for t in step) for step in zip(*curves) if key in step[0]]
                for key in ("excitation", "inhibition", "activity", "energy", "depth",
                            "correct", "silent", "error", "after", "after_i")}
    return dict(version=52, pairs=pairs, summary=summary)


if __name__ == "__main__":
    report = evaluate()
    Path("mara_v52.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")

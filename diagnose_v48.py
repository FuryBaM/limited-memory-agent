"""Deterministic experiments. No clock phase is supplied to the learner."""
import json
from pathlib import Path
from random import Random

from mara.dialogue48 import Core48, Rhythm, SECOND
from mara.metabolism import MetabolicConfig


def fresh():
    return Core48(seed=42, backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def status(core):
    s = core.chemistry
    return dict(seconds=core.elapsed_ns/SECOND, energy=core.energy, depth=s.sleep_depth,
                pressure=s.adenosine, arousal=s.noradrenaline, stress=s.cortisol)


class NoPersistence(Rhythm):
    persistence = 0.


def timeline(active=False, persistence=True):
    c = fresh()
    if not persistence:
        c.chemistry = NoPersistence()
    rows = [status(c)]
    for i in range(240):
        c.advance(1)
        answer = c.hear(("дом","звук","лай")[i%3]).text if active else None
        rows.append(dict(**status(c), answer=answer))
    # Crossing is a reporting convention only. It never enters advance().
    peaks = [b["seconds"] for a,b in zip(rows, rows[1:]) if a["depth"] < .5 <= b["depth"]]
    return dict(entries=peaks, rows=rows)


def stimulus(target):
    c = fresh()
    for _ in range(8):
        c.sense("sensor", [1.], [1.])
    c.advance(66)
    before = status(c)
    _, change = c.sense("sensor", [1.], [target])
    after = status(c)
    forecast, _ = c.sense("sensor", [1.])
    c.advance(3)
    return dict(before=before, after=after, surprise=change.surprise, eta=change.eta,
                next_prediction=forecast.prediction[0], later=status(c))


def traffic(burst):
    c = fresh()
    rng = Random(471)
    inputs = [x for _ in range(24) for x in ("звук", rng.choice(("лай","шум")))]
    replies = 0
    for i, text in enumerate(inputs):
        c.advance((8 if i%8 == 0 else 0) if burst else 1)
        replies += c.hear(text).allowed
    end = status(c)
    c.advance(24)
    return dict(replies=replies, end=end, later=status(c))


def evaluate():
    return dict(version=48, quiet=timeline(), control=timeline(persistence=False),
                sustained=timeline(active=True), expected=stimulus(1.), unexpected=stimulus(-1.),
                uniform=traffic(False), bursts=traffic(True))


if __name__ == "__main__":
    Path("mara_v48.json").write_text(json.dumps(evaluate(), ensure_ascii=False, allow_nan=False,
                                                 indent=2), encoding="utf-8")

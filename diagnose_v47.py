"""Matched input streams for evaluating the six functional modulators."""
from dataclasses import asdict
from pathlib import Path
from random import Random
import json

from diagnose_v44 import make_core
from mara.dialogue47 import Core47
from diagnose_v45 import episodes


def fresh(enabled=True):
    core = make_core(Core47)
    core.chemistry.enabled = enabled
    return core


def state(core):
    s = core.chemistry
    return dict(**asdict(s), energy=core.energy, attention=s.attention,
                plasticity=s.plasticity, effort=s.effort)


def stream(enabled, randomize, seed):
    core = fresh(enabled)
    rng = Random(seed)
    rows = []
    for i in range(32):
        target = rng.choice(("лай", "шум")) if randomize else "лай"
        guess = core.hear("звук")
        cost = core.metabolism.last.total_cost
        settled = core.hear(target)
        m = settled.measurements[-1]
        rows.append(dict(step=i, target=target, answer=guess.text, correct=guess.text == target,
                         cost=cost, surprise=m.surprise, eta=m.eta, **state(core)))
    return rows


def compare(enabled, randomize):
    runs = [stream(enabled, randomize, seed) for seed in range(470,474)]
    scored = [r for run in runs for r in run[8:]]
    spoken = [r for r in scored if r["answer"]]
    hits = sum(r["correct"] for r in spoken)
    return dict(total=len(scored), correct=hits, wrong=len(spoken)-hits,
                silent=len(scored)-len(spoken), accuracy=hits/len(spoken) if spoken else None,
                mean_cost=sum(r["cost"] for r in scored)/len(scored), example=runs[0])


def reversal(enabled):
    core = fresh(enabled)
    rows = []
    for target in [1.]*10 + [-1.]*10 + [1.]*10:
        f, update = core.sense("signal", [1.], [target])
        rows.append(dict(target=target, forecast=f.prediction[0] if f.prediction else None,
                         surprise=update.surprise, eta=update.eta, **state(core)))
    return rows


def feedback(benefit, harm):
    core = fresh()
    for s in ("дом", "звук", "лай", "дом", "звук"):
        core.hear(s)
    before = state(core)
    core.outcome("A", core.action_token("A"), benefit, harm)
    return dict(before=before, after=state(core))


def recovery(enabled):
    core = fresh(enabled)
    rng = Random(471)
    rows = []
    for _ in range(24):
        for s in ("звук", rng.choice(("лай", "шум"))):
            core.hear(s)
            rows.append(dict(phase="active", **state(core)))
    for _ in range(24):
        core.tick_idle()
        rows.append(dict(phase="idle", **state(core)))
    return rows


class Control(Core47):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, modulation=False, **kwargs)


def delayed(cls, gap):
    words = ["дом", "лес", "звук", "лай", "шум", "пауза"]
    samples = [s for seed in (470,471) for s in episodes(cls, words, seed, gap) if s["run"] >= 2]
    hits = sum(s["correct"] for s in samples)
    silent = sum(not s["actual"] for s in samples)
    return dict(correct=hits, silent=silent, wrong=len(samples)-hits-silent, total=len(samples))


def evaluate():
    report = dict(version=47, seeds=list(range(470,474)), warmup=8,
                  payoff=feedback(1., 0.), loss=feedback(0., 1.))
    for enabled, name in [(False,"control"), (True,"modulated")]:
        gaps = {str(n): delayed(Core47 if enabled else Control, n) for n in (6,12,20)}
        report[name] = dict(delayed=gaps, stable=compare(enabled, False), random=compare(enabled, True),
                            reversal=reversal(enabled), recovery=recovery(enabled))
    return report


if __name__ == "__main__":
    Path("mara_v47.json").write_text(json.dumps(evaluate(), ensure_ascii=False, indent=2,
                                                  allow_nan=False), encoding="utf-8")

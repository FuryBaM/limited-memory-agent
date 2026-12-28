"""Controlled measurements of internal dynamics. Targets are never injected in silence."""
import json
from pathlib import Path
from mara.dialogue49 import Core49, Dynamics, transitions
from mara.metabolism import MetabolicConfig

CHAIN = ("собака", "Барсик", "плавать", "вода", "река")


def fresh(seed=42, dynamics=Dynamics()):
    return Core49(seed=seed, backend="py", dynamics=dynamics,
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def status(core):
    return dict(seconds=core.elapsed_ns/1e9, energy=core.energy, depth=core.chemistry.sleep_depth,
                cost=core.inner_cost, conflict=core.conflict)


def evidence(c):
    return [(r.speaker, r.cue, r.value, r.strength, r.residual) for r in transitions(c.associative)]


def sample(c, steps):
    before = evidence(c)
    count = len(c.associative)
    clock = c.memory.clock
    rows = []
    for _ in range(steps):
        c.advance(.1)
        units = c.activity()
        rows.append(dict(**status(c), a=[r["activation"] for r in units],
                         w=[r["facilitation"] for r in units]))
    return dict(labels=[r["prediction"] for r in units],
                peak_times=[round(max(rows, key=lambda r: r["a"][i])["seconds"]-rows[0]["seconds"]+.1, 2)
                            for i in range(len(units))],
                peaks=[max(r["a"][i] for r in rows) for i in range(len(units))],
                cost=sum(r["cost"] for r in rows), conflict=max(r["conflict"] for r in rows),
                unchanged=before == evidence(c) and clock == c.memory.clock and count == len(c.associative),
                rows=[dict(seconds=r["seconds"], energy=round(r["energy"], 6),
                           depth=round(r["depth"], 6), cost=round(r["cost"], 10),
                           conflict=round(r["conflict"], 6),
                           a=[round(v, 6) for v in r["a"]], w=[round(v, 6) for v in r["w"]])
                      for r in rows])


def experiment(cfg=Dynamics(), seed=42, prompt=True, broken=False, words=CHAIN):
    c = fresh(seed, cfg)
    for i, word in enumerate(words):
        if broken and i == 2:
            c.advance(7)
        c.hear(word)
    if prompt:
        c.advance(8)
        c.hear(words[0])
    return sample(c, 60 if prompt else 800)


def rivalry(other):
    c = fresh()
    for answer in ("лай", other):
        c.hear("звук")
        c.hear(answer)
        c.advance(8)
    c.hear("звук")
    return sample(c, 40)


def evaluate():
    stats = []
    for seed in range(10):
        words = ("вэм", "зор", "кув", "тэн", "мюл")
        on = experiment(seed=seed, words=words)
        off = experiment(Dynamics(spread=0.), seed, words=words)
        stats.append(dict(seed=seed, on=on["peaks"][-1], off=off["peaks"][-1],
                          times=on["peak_times"]))
    return dict(version=49, prompted=experiment(), isolated=experiment(Dynamics(spread=0.)),
                broken=experiment(broken=True), spontaneous=experiment(prompt=False),
                fixed=experiment(Dynamics(plasticity=0.), prompt=False),
                no_replay=experiment(Dynamics(replay=0.), prompt=False),
                no_noise=experiment(Dynamics(noise=0.), prompt=False),
                agreement=rivalry("лай"), rivalry=rivalry("шум"), invented=stats)


if __name__ == "__main__":
    Path("mara_v49.json").write_text(json.dumps(evaluate(), ensure_ascii=False,
                                                 allow_nan=False), encoding="utf-8")

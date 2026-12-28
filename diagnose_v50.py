"""Paired intervention on the rest interval only. No policy changes."""
import json
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from diagnose_v49 import fresh, status, evidence
from mara.dialogue48 import Core48
from mara.dialogue49 import Core49, transitions

ARMS = ("active", "off", "matched", "fixed")
SEEDS = tuple(range(5000, 5016))
REST = 80
EXPOSURES = 16


def curriculum(seed):
    rng = Random(seed)
    def word():
        return "".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя", k=6))

    a,b,c,d,x,y = [word() for _ in range(6)]
    bridge = [f"{a} {c}", x, f"{b} {c}", x, f"{a} {d}", y]
    bridge_test = (f"{b} {d}", y)
    left, right, cue, one, two = [word() for _ in range(5)]
    episodes = [(left, cue, one), (right, cue, two)]
    rng.shuffle(episodes)
    history = [token for triple in episodes for token in triple]
    parts = [word() for _ in range(12)]
    order = rng.sample(range(3), 3)
    def pair(bits):
        u = [parts[i*2+bit] for i,bit in enumerate(bits)]
        v = [parts[6+i*2+bit] for i,bit in enumerate(bits)]
        return " ".join(u), " ".join(v[i] for i in order)
    pairs = [pair(bits) for bits in ((0,0,0),(1,0,0),(0,1,0),(0,0,1))]
    rng.shuffle(pairs)
    transfer = [text for example in pairs for text in example]
    old, known, new = word(), word(), word()
    train = dict(bridge=bridge, conflict=history, transfer=transfer, change=[old,known]*2)
    probes = dict(bridge=[("bridge", *bridge_test)], transfer=[("transfer", *pair((1,1,1)))],
                  conflict=[("conflict", (ctx, cue), value) for ctx, cue, value in episodes],
                  unsupported=[("bridge", f"{a} {word()}", None),
                               ("transfer", f"{parts[0]} {parts[2]} {word()}", None)])
    return train, probes, (old, new)


class RestTrial(Core49):
    """Intervention isolated in the harness. Reload as plain Core49 for every probe."""
    def rest(self, arm, trajectory):
        self.samples = []
        self.reference = trajectory
        self.run_step = dict(active=Core49._step, off=Core48._step,
                             matched=Core48._step, fixed=Core49._step)[arm]
        config = self.dynamics
        if arm == "fixed":
            self.dynamics = replace(config, plasticity=0.)
        if arm in ("off","matched"):
            for row in transitions(self.associative):
                row.inner = (0.,0.,0.,row.inner[3])
        self.advance(REST)
        self.dynamics = config

    def _step(self, index):
        self.inner_cost = 0.
        self.run_step(self, index)
        self.samples.append((self.energy, self.chemistry.adenosine, self.inner_cost))
        # Match every step, not just the terminal energy. No answer crosses arms.
        if self.reference is not None:
            self.field.energy, self.chemistry.adenosine, _ = self.reference[len(self.samples)-1]


def measure(path, tests, change):
    result = {}
    for kind, probes in tests.items():
        rows = []
        for sid, prompt, target in probes:
            c = Core49.load(path, backend="py")
            for text in ([prompt] if isinstance(prompt, str) else prompt):
                turn = c.hear(text, sid)
            rows.append(dict(answer=turn.text, target=target, source=turn.source))
        result[kind] = rows
    # Only this separate branch ever sees the new continuation. Predict first.
    c = Core49.load(path, backend="py")
    cue, new = change
    curve = []
    for i in range(EXPOSURES+1):
        guess = c.hear(cue, "change")
        curve.append(dict(seen=i, answer=guess.text, correct=guess.text==new))
        if i < EXPOSURES:
            settled = c.hear(new, "change")
            curve[-1]["error"] = settled.measurements[-1].surprise
            c.advance(2)
    first = next((i for i in range(EXPOSURES) if curve[i]["correct"]
                  and curve[i+1]["correct"]), None)
    result["change"] = dict(target=new, curve=curve, first_pair=first)
    return result


def paired(seed):
    train, tests, change = curriculum(seed)
    model = fresh(seed)
    for sid, inputs in train.items():
        for text in inputs:
            model.hear(text, sid)
    results = {}
    trajectory = None
    with TemporaryDirectory() as tmp:
        start, end = Path(tmp)/"start.json", Path(tmp)/"end.json"
        model.save(start)
        for arm in ARMS:
            c = RestTrial.load(start, backend="py")
            before = (evidence(c), c.memory.clock, len(c.associative))
            c.rest(arm, trajectory if arm in ("matched","fixed") else None)
            if before != (evidence(c), c.memory.clock, len(c.associative)):
                raise RuntimeError("evidence changed during rest")
            if arm == "active":
                trajectory = c.samples
                physiology = (c.energy, asdict(c.chemistry))
            if arm in ("matched","fixed") and (c.energy, asdict(c.chemistry)) != physiology:
                raise RuntimeError("unmatched physiological state")
            rows = transitions(c.associative)
            rest = dict(energy=c.energy, depth=c.chemistry.sleep_depth,
                        field_cost=sum(s[2] for s in c.samples),
                        charged=sum(s[2] for s in (c.reference or c.samples)),
                        facilitation=sum(r.inner[3] for r in rows))
            c.save(end)
            results[arm] = dict(rest=rest, **measure(end, tests, change))
    return dict(seed=seed, arms=results)


def summarize(pairs, arm):
    trials = [p["arms"][arm] for p in pairs]
    out = {"rest": {k:mean(t["rest"][k] for t in trials) for k in trials[0]["rest"]}}
    for kind in ("bridge","conflict","transfer","unsupported"):
        rows = [r for t in trials for r in t[kind]]
        spoken = sum(bool(r["answer"]) for r in rows)
        hits = sum(r["answer"] == r["target"] for r in rows)
        out[kind] = dict(total=len(rows), correct=hits, wrong=spoken-hits, silent=len(rows)-spoken)
    times = [t["change"]["first_pair"] for t in trials]
    out["change"] = dict(solved=sum(v is not None for v in times),
                         capped_mean=mean(EXPOSURES if v is None else v for v in times),
                         mean_error=[mean(t["change"]["curve"][i]["error"] for t in trials)
                                     for i in range(EXPOSURES)],
                         hits=[sum(t["change"]["curve"][i]["correct"] for t in trials)
                               for i in range(EXPOSURES+1)])
    return out


def differences(pairs, control):
    counts = {}
    for kind in ("bridge", "conflict", "transfer", "unsupported"):
        delta = []
        for pair in pairs:
            arms = pair["arms"]
            for a,b in zip(arms["active"][kind], arms[control][kind], strict=True):
                target = a["target"] or ""
                delta.append(int(a["answer"] == target)-int(b["answer"] == target))
        counts[kind] = dict(better=delta.count(1), equal=delta.count(0), worse=delta.count(-1))
    return counts


def evaluate(seeds=SEEDS):
    pairs = [paired(seed) for seed in seeds]
    return dict(version=50, rest_seconds=REST, pairs=pairs,
                active_vs={arm:differences(pairs, arm) for arm in ARMS[1:]},
                summary={arm:summarize(pairs, arm) for arm in ARMS})


if __name__ == "__main__":
    Path("mara_v50.json").write_text(json.dumps(evaluate(), ensure_ascii=False,
                                                 allow_nan=False), encoding="utf-8")

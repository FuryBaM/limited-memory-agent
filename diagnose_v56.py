"""V56 paired online learning. State checks are outside CPU timers."""
import json
from pathlib import Path
from random import Random
from statistics import median
from time import thread_time_ns

from diagnose_v49 import status
from mara.dialogue55 import Core55, NAMES, available, select
from mara.dialogue56 import Core56
from mara.metabolism import MetabolicConfig

STREAMS = (("mixed", None), ("int4_sr",101), ("int4_sr",202), ("int4_sr",303))


def fresh(seed=42, precision="mixed", simd="auto", rounding_seed=None):
    cls = Core55 if simd == "v55" else Core56
    return cls(seed=seed, precision=precision, backend="py", rounding_seed=rounding_seed,
               simd="auto" if simd == "v55" else simd,
               metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def state(c):
    return (c.dump_internal(), c.associative.semantic.dump(), c.energy, c.chemistry.dump(),
            c.hypothesis_cost, c.elapsed_ns)


def trial(seed, precision, stream, modes):
    rng = Random(seed)
    a,b,c,d,y = ["".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя", k=6)) for _ in range(5)]
    agents = {m:fresh(seed,precision,m,stream) for m in modes}
    for core in agents.values():
        for word in (a,b,c,d):
            core.hear(word)
        core.advance(80)
    ref = state(agents["v55"])
    initial = {m:state(core)==ref for m,core in agents.items()}
    results = {m:[] for m in modes}
    order = modes.copy()
    rng.shuffle(order)
    for i,target in enumerate([y]*6+[d]*6):
        offset = i%len(order)
        for mode in order[offset:]+order[:offset]:
            core = agents[mode]
            start = thread_time_ns()
            reply = core.hear(a)
            outcome = core.hear(target)
            learned = thread_time_ns()
            core.advance(7)
            end = thread_time_ns()
            results[mode].append(dict(text=reply.text, outcome=outcome.text, target=target,
                error=outcome.measurements[-1].surprise, energy=core.energy,
                activity=core.hypotheses(a).get(d,0.), rest_us=(end-learned)/1000,
                hear_us=(learned-start)/2000, cycle_us=(end-start)/1000))
        ref = state(agents["v55"])
        for m,core in agents.items():
            actual = state(core)
            results[m][-1]["identical"] = actual == ref
            results[m][-1]["packed_equal"] = actual[0]["state"]["packed"] == ref[0]["state"]["packed"]
    return dict(seed=seed, precision=precision, rounding=stream, initial=initial, results=results)


def evaluate(seeds=range(5100,5104), streams=STREAMS):
    modes = list(dict.fromkeys(["v55","scalar",NAMES[select("auto")]]))
    trials = [trial(seed,p,r,modes) for seed in seeds for p,r in streams]
    summary = {}
    for m in modes:
        points = [(x,y) for t in trials for x,y in zip(t["results"]["v55"], t["results"][m])]
        s = summary[m] = dict(turns=2*len(points),
            different=sum(x[k]!=y[k] for x,y in points for k in ("text","outcome")),
            state_mismatch=sum(not t["initial"][m] for t in trials)+sum(not y["identical"] for x,y in points),
            packed_mismatch=sum(not y["packed_equal"] for x,y in points),
            max_delta=max(abs(x[k]-y[k]) for x,y in points for k in ("error","activity","energy")))
        for op in ("hear","rest","cycle"):
            key = op+"_us"
            s[key] = median(y[key] for x,y in points)
            s[op+"_speedup"] = median(x[key]/y[key] for x,y in points)
    return dict(version=56, selected=modes[-1], trials=trials, summary=summary)


if __name__ == "__main__":
    data = evaluate()
    Path("mara_v56.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(data["summary"])

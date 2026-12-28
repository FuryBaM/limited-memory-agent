"""V55. One-thread timings for resident planes and the real online learner."""
from array import array
import ctypes as C
import json
from pathlib import Path
from random import Random
from statistics import median
from time import thread_time_ns

from diagnose_v49 import status
from mara.dialogue54 import Core54
from mara.dialogue55 import Core55, NAMES, available, kernels, select
from mara.metabolism import MetabolicConfig
from mara.tensor_backend import check

SIZES = (10_000, 100_000, 1_000_000, 10_000_000)
STREAMS = (("mixed", None), ("int4_sr",101), ("int4_sr",202), ("int4_sr",303))


def fresh(seed=42, precision="mixed", simd="auto", rounding_seed=None):
    args = dict(seed=seed, precision=precision, backend="py", rounding_seed=rounding_seed,
                metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))
    if simd == "v54":
        return Core54(**args)
    return Core55(simd=simd, **args)


def bank(n, seed=55):
    rng = Random(seed)
    words = (n+63)//64
    def bits(count):
        return array("Q", rng.randbytes(8*count*words))
    weights, query = bits(4), bits(4)
    masks = bits(2)
    for i in range(words):
        masks[i+words] &= ~masks[i]
    return weights, query, masks


def cycle(mode, n, weights, query, masks):
    words = (n+63)//64
    if n<=0 or any(buf.typecode!="Q" or len(buf)!=width*words
                   for buf,width in ((weights,4),(query,4),(masks,2))):
        raise ValueError("invalid plane dimensions")
    out = C.c_int64()
    check(kernels().mara_simd_cycle(select(mode), n, weights.buffer_info()[0],
          query.buffer_info()[0], masks.buffer_info()[0], C.byref(out)))
    return out.value


def benchmark(n, repeats=9):
    # Copies and parity checks are outside the timer. Repeat a changing cycle
    # for small banks to amortize the clock and FFI overhead.
    orig, query, masks = bank(n)
    backends = available()
    times = {name:[] for name in backends}
    count = max(1, 1_000_000//n)
    fn = kernels().mara_simd_cycle
    for rep in range(repeats+2):
        order = backends[rep%len(backends):]+backends[:rep%len(backends)]
        reference = None
        for name in order:
            data = orig[:]
            result = C.c_int64()
            args = (select(name),n,data.buffer_info()[0],query.buffer_info()[0],
                    masks.buffer_info()[0],C.byref(result))
            start = thread_time_ns()
            for _ in range(count):
                check(fn(*args))
            elapsed = (thread_time_ns()-start)/1000/count
            if rep>=2:
                times[name].append(elapsed)
            if reference is None:
                reference = data, result.value
            elif reference != (data,result.value):
                raise AssertionError(f"SIMD mismatch for {name} on {n} weights")
    return dict(bytes=len(orig)*8, cycles=count, checksum=result.value,
                us={name:median(t) for name,t in times.items()}, samples=times)


def paired_conversation(seed, precision, stream, modes):
    rng = Random(seed)
    a,b,c,d,y = ["".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя", k=6)) for _ in range(5)]
    agents = {m:fresh(seed,precision,m,stream) for m in modes}
    for core in agents.values():
        for word in (a,b,c,d):
            core.hear(word)
        core.advance(80)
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
                activity=core.hypotheses(a).get(d,0.),
                hear_us=(learned-start)/2000, cycle_us=(end-start)/1000))
    states = {m:(c.dump_internal(),c.associative.semantic.dump()) for m,c in agents.items()}
    return dict(seed=seed,precision=precision,rounding=stream,results=results,
                identical={k:v==states["v54"] for k,v in states.items()})


def evaluate(seeds=range(5100,5104), sizes=SIZES, streams=STREAMS):
    timings = {}
    for n in sizes:
        row = benchmark(n)
        row["speedup"] = {m:median(a/b for a,b in zip(row["samples"]["scalar"],samples))
                          for m,samples in row["samples"].items()}
        timings[str(n)] = row
    modes = ["v54", *available()]
    trials = [paired_conversation(seed,precision,stream,modes)
              for seed in seeds for precision,stream in streams]
    summary = {}
    for mode in modes:
        points = [(x,y) for t in trials for x,y in zip(t["results"]["v54"], t["results"][mode])]
        summary[mode] = dict(turns=2*len(points),
            different=sum(x[k]!=y[k] for x,y in points for k in ("text","outcome")),
            state_mismatch=sum(not t["identical"][mode] for t in trials),
            max_delta=max(abs(x[k]-y[k]) for x,y in points for k in ("error","activity","energy")),
            hear_us=median(y["hear_us"] for x,y in points),
            cycle_us=median(y["cycle_us"] for x,y in points),
            hear_speedup=median(x["hear_us"]/y["hear_us"] for x,y in points),
            cycle_speedup=median(x["cycle_us"]/y["cycle_us"] for x,y in points),
            total_ms=sum(y["cycle_us"] for x,y in points)/1000)
    return dict(version=55, selected=NAMES[select("auto")], benchmark=timings,
                trials=trials, summary=summary)


if __name__ == "__main__":
    data = evaluate()
    Path("mara_v55.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(data["summary"])

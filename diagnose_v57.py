"""One warm-up and three paired one-second native trajectories per layout."""
import ctypes as C
import hashlib
import json
import subprocess
import sys
from array import array
from pathlib import Path
from random import Random
from statistics import median
from time import thread_time_ns, perf_counter_ns

from diagnose_v49 import status
from mara.dialogue55 import available, NAMES, select
from mara.dialogue56 import Rhythm, Transition, native_rest
from mara.dialogue57 import Core57, LAYOUTS, native57
from mara.metabolism import MetabolicConfig
from mara.tensor_backend import check

SIZES = (200, 1000, 10000, 100000)


def fresh(seed=42, precision="mixed", **kwargs):
    return Core57(seed=seed, precision=precision, backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045), **kwargs)


def fixture(n):
    # Shuffled destinations and two outgoing edges per cue. Distinct speakers share no pools.
    rows = (Transition*n)()
    rng = Random(57)
    for i,r in enumerate(rows):
        group = i//200
        base = 200*group
        size = min(200, n-base)
        r.speaker, r.cue = group, base+(i-base)//2
        r.dest = base+rng.randrange((size+1)//2)
        r.inhibit = 1
        r.strength, r.salience = rng.random(), rng.random()
        r.inner[:] = (rng.random(), .01*rng.random(), .03, .05)
        r.projection[i%32] = 1.
        r.origin[(i+2)%32] = .08
        r.hypothesis[(i+3)%32] = .04
        r.inhibition[(i+1)%32] = .02
    return rows


def worker(n, precision, layout, repeats=3, simd="auto"):
    import resource
    rng = Random(571)
    rows = fixture(n)
    bits = 16 if precision=="mixed" else 4
    # Pre-generated input for all ten steps. Timings include native scratch allocation.
    noise = array("d", (rng.uniform(-.055,.055) for _ in range(n*10)))
    draws = array("d", (rng.random() for _ in range(n*960*(bits==4))))
    isa = select(simd)
    fn = native_rest() if layout=="v56" else native57()
    extra = () if layout=="v56" else (LAYOUTS.index(layout),)
    samples = []
    s = Rhythm(energy=.9, persistence=.95, spread=1, plasticity=1, replay=1, enabled=1)
    for k in range(repeats+1):
        args = (isa,10,n,bits,C.byref(s),rows,noise.buffer_info()[0],draws.buffer_info()[0],*extra)
        wall = perf_counter_ns()
        start = thread_time_ns()
        rc = fn(*args)
        elapsed = (thread_time_ns()-start)/1e6
        wall_ms = (perf_counter_ns()-wall)/1e6
        check(rc)
        digest = hashlib.sha256(rows)
        digest.update(s)
        if k:
            samples.append(dict(ms=elapsed, wall_ms=wall_ms, digest=digest.hexdigest(),
                                energy=s.energy, draws=s.used))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ms = median(x["ms"] for x in samples)
    return dict(layout=layout, isa=NAMES[isa], ms=ms, ticks_s=10000/ms,
                million_edges_s=.01*n/ms, rss_mib=rss/(2**20 if sys.platform=="darwin" else 1024),
                samples=samples)


def scale(n, precision, repeats, simd):
    results = {}
    order = list(LAYOUTS)
    Random(57+n).shuffle(order)
    if select(simd)!=1:
        order.append("scalar")
    for layout in order:
        method, isa = ("combined","scalar") if layout=="scalar" else (layout,simd)
        args = [sys.executable,str(Path(__file__).resolve()),str(n),precision,method,str(repeats),isa]
        results[layout] = json.loads(subprocess.check_output(args, text=True))
    ref = results["v56"]["samples"]
    for r in results.values():
        pairs = list(zip(ref,r["samples"]))
        r["identical"] = all(a["digest"]==b["digest"] for a,b in pairs)
        r["speedup"] = median(a["ms"]/b["ms"] for a,b in pairs)
    return dict(n=n,precision=precision,results=results)


def text_probe(seeds=range(10)):
    from mara.chunks57 import Chunks
    from mara.dialogue51 import HypothesisField
    # Evaluation-only grouping. The learner gets a shuffled stream of vectors.
    phrases = [
        ("река течёт", "вода в реке", "плавать в реке", "река разлилась", "лодка у берега"),
        ("собака лает", "гулять с собакой", "собака ест", "собака бежит", "щенок виляет хвостом"),
        ("читать книгу", "книга на столе", "открыть книгу", "книга упала", "роман о путешествиях"),
        ("поезд прибыл", "билет на поезд", "поезд уехал", "поезд задержали", "вагоны у перрона"),
        ("печь хлеб", "хлеб в печи", "нарезать хлеб", "хлеб остыл", "булка из пекарни"),
        ("звезда в небе", "яркая звезда", "звёзды светят", "звезда погасла", "созвездие над горизонтом"),
    ]
    encode = HypothesisField(fresh(),"A","").encode
    vectors = [[encode(x) for x in group] for group in phrases]
    training = [x for group in vectors for x in group[:3]]
    def measure(bank):
        ids = [[bank.respond(x)[0] for x in g] for g in vectors]
        rates = []
        for j in (3,4):
            for same in (True,False):
                hits = [g[j]==h[i] for a,g in enumerate(ids) for b,h in enumerate(ids)
                        if (a==b)==same for i in range(3)]
                rates.append(sum(hits)/len(hits))
        return rates
    trials = []
    for seed in seeds:
        model, rng = Chunks(seed), Random(seed)
        before = measure(model)
        for _ in range(10):
            for x in rng.sample(training,len(training)):
                model.respond(x,learn=True)
        trials.append(dict(seed=seed,before=before,after=measure(model)))
    return dict(phrases=phrases,trials=trials,**{k:[sum(t[k][i] for t in trials)/len(trials)
                for i in range(4)] for k in ("before","after")})


def evaluate(sizes=SIZES, repeats=3, simd="auto"):
    from mara.chunks57 import experiment
    trials = []
    for n in sizes:
        for precision in ("mixed","int4_sr"):
            print(n,precision,flush=True)
            trials.append(scale(n,precision,repeats,simd))
    return dict(version=57,selected=NAMES[select(simd)],trials=trials,chunks=experiment(),text=text_probe())


if __name__ == "__main__":
    if len(sys.argv)==6:
        _,n,p,m,k,isa = sys.argv
        print(json.dumps(worker(int(n),p,m,int(k),isa),allow_nan=False))
    else:
        Path("mara_v57.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

"""V58 native rest benchmark and paired dialogue probes."""
import ctypes as C
import json
from array import array
from pathlib import Path
from random import Random
from statistics import median, mean
from struct import pack_into
from time import thread_time_ns, perf_counter_ns

from diagnose_v49 import status
from mara.dialogue55 import available, NAMES, select
from mara.dialogue56 import Rhythm
from mara.dialogue57 import Core57
from mara.dialogue58 import Row, Core58, control, native58, check
from mara.metabolism import MetabolicConfig


def fresh(seed=42,precision="int4_sr",**kwargs):
    return Core58(seed=seed,precision=precision,backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kwargs)


def fixture(n):
    # Same fan-in, scalar state and one-hot coordinates as V57, now packed.
    rows = (Row*n)()
    blocks = C.create_string_buffer(60*n)
    basis = (C.c_double*1024)()
    for j in range(32):
        basis[33*j] = 1
    rng = Random(57)
    for i,r in enumerate(rows):
        group = i//200
        base = 200*group
        size = min(200,n-base)
        r.speaker,r.cue = group,base+(i-base)//2
        r.dest = base+rng.randrange((size+1)//2)
        r.inhibit = 1
        r.strength,r.salience = rng.random(),rng.random()
        r.inner[:] = (rng.random(),.01*rng.random(),.03,.05)
        r.projection = C.addressof(basis)+256*(i%32)
        for j,(offset,weight) in enumerate(((2,.08),(3,.04),(1,.02))):
            pos = 60*i+20*j
            bit = 1<<((i+offset)%32)
            pack_into("<f4I",blocks,pos,weight/7,bit,bit,bit,0)
            r.block[j] = C.addressof(blocks)+pos
    return rows,blocks,basis


def benchmark(n=100000,repeats=7,stride=16,hold=2,simd="auto"):
    import resource
    import sys
    rows,blocks,basis = fixture(n)
    s = Rhythm(energy=.9,persistence=.95,spread=1,plasticity=1,replay=1,enabled=1)
    c = control(571,stride,hold)
    rng = Random(571)
    noise = array("d",(rng.uniform(-.055,.055) for _ in range(n*10)))
    fn = native58().mara_rest58
    args = (select(simd),10,n,C.byref(s),rows,noise.buffer_info()[0],C.byref(c))
    samples = []
    for rep in range(repeats+1):
        wall = perf_counter_ns()
        cpu = thread_time_ns()
        rc = fn(*args)
        ms = (thread_time_ns()-cpu)/1e6
        wall_ms = (perf_counter_ns()-wall)/1e6
        check(rc)
        if rep:
            samples.append(dict(ms=ms,wall_ms=wall_ms,winners=c.winners,skipped=c.skipped,
                                reads=c.reads,writes=c.writes,energy=s.energy))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(n=n,stride=stride,hold=hold,isa=NAMES[args[0]],samples=samples,
                cpu_ticks_s=10000/median(x["ms"] for x in samples),
                wall_ticks_s=10000/median(x["wall_ms"] for x in samples),
                worst_ticks_s=10000/max(x["wall_ms"] for x in samples),
                peak_mib=rss/(2**20 if sys.platform=="darwin" else 1024),
                payload_bytes=C.sizeof(blocks),metadata_bytes=C.sizeof(rows))


def compare(seed,agents=None):
    rng = Random(seed)
    a,b,c,d,y = ["".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя",k=6)) for _ in range(5)]
    if agents is None:
        agents = dict(v57=Core57(seed=seed,precision="int4_sr",backend="py",
                             metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045)),
                  sr4=fresh(seed,stride=1,hold=0), sparse=fresh(seed,hold=0), v58=fresh(seed))
    results = {}
    for key,core in agents.items():
        for word in (a,b,c,d):
            core.hear(word)
        core.advance(80)
        data = []
        for target in [y]*6+[d]*6:
            activity = core.hypotheses(a).get(d,0.)
            reply = core.hear(a)
            outcome = core.hear(target)
            data.append(dict(text=reply.text,outcome=outcome.text,target=target,
                             error=outcome.measurements[-1].surprise,activity=activity))
            core.advance(7)
        results[key] = data
    return dict(seed=seed,results=results)


def evaluate(sizes=(200,1000,10000,100000),repeats=7,seeds=range(5100,5104)):
    timings = []
    for n in sizes:
        print(n,flush=True)
        timings.append(benchmark(n,repeats))
    trials = [compare(seed) for seed in seeds]
    summary = {}
    for mode in trials[0]["results"]:
        pairs = [(x,y) for t in trials for x,y in zip(t["results"]["v57"],t["results"][mode])]
        summary[mode] = dict(turns=2*len(pairs),different=sum(x[k]!=y[k] for x,y in pairs
                             for k in ("text","outcome")),mean_error=mean(y["error"] for x,y in pairs),
                             hits=sum(y["text"]==y["target"] for x,y in pairs),
                             max_activity_delta=max(abs(x["activity"]-y["activity"]) for x,y in pairs))
    return dict(version=58,selected=NAMES[select("auto")],timings=timings,trials=trials,summary=summary)


if __name__=="__main__":
    report = evaluate()
    Path("mara_v58.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(report["summary"])

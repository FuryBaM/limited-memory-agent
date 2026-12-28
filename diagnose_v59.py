"""V59. Rotate native implementations on identical initial data and input noise."""
import ctypes as C
from array import array
import json
import math
from pathlib import Path
from random import Random
from statistics import mean,median
from time import perf_counter_ns,thread_time_ns

from diagnose_v49 import status
from diagnose_v58 import fixture, fresh as old
from mara.dialogue55 import available,NAMES,select
from mara.dialogue56 import Rhythm
from mara.dialogue58 import control,native58,check,Chunks58
from mara.dialogue59 import Core59,Chunks59,native59,convert
from mara.metabolism import MetabolicConfig


def fresh(seed=42,precision="int4_sr",**kw):
    return Core59(seed=seed,precision=precision,backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def tanh_error(mode):
    x = array("f",(i/10000 for i in range(-100000,100001)))
    y = array("f",[0.])*len(x)
    check(native59().mara_tanh59(select(mode),len(x),x.buffer_info()[0],y.buffer_info()[0]))
    err,at = max((abs(math.tanh(a)-b),a) for a,b in zip(x,y))
    return dict(max_abs=err,at=at,points=len(x))


def bench(n=100000,repeats=7):
    rng = Random(571)
    noise = array("d",(rng.uniform(-.055,.055) for _ in range(n*10)))
    rows,blocks,basis = fixture(n)
    start_rows,start_blocks = bytes(rows),bytes(blocks)
    methods = {"v58":("auto",None),"packed":("auto",0),"pade":("auto",1)}
    methods.update({name:(name,3) for name in available()})
    samples = {name:[] for name in methods}
    # Each variant keeps its own evolving state. Restore to the same addresses
    # outside timers to control for allocation and cache layout.
    states = {}
    for name,(mode,flags) in methods.items():
        C.memmove(blocks,start_blocks,len(start_blocks))
        if flags is not None:
            convert(blocks)
        states[name] = (start_rows,bytes(blocks),control(571,16,2),
                        Rhythm(energy=.9,persistence=.95,spread=1,plasticity=1,replay=1,enabled=1))
    order = list(methods)
    for rep in range(repeats+1):
        order = order[1:]+order[:1]
        for name in order:
            mode,flags = methods[name]
            raw,weights,c,s = states[name]
            C.memmove(rows,raw,len(raw))
            C.memmove(blocks,weights,len(weights))
            fn = native58().mara_rest58 if flags is None else native59().mara_rest59
            args = (select(mode),10,n,C.byref(s),rows,noise.buffer_info()[0],C.byref(c))
            if flags is not None:
                args += (flags,)
            wall,cpu = perf_counter_ns(),thread_time_ns()
            rc = fn(*args)
            ms = (thread_time_ns()-cpu)/1e7
            elapsed = (perf_counter_ns()-wall)/1e7
            check(rc)
            states[name] = (bytes(rows),bytes(blocks),c,s)
            if rep:
                samples[name].append(dict(wall_ms=elapsed,cpu_ms=ms,energy=s.energy,
                                          winners=c.winners,reads=c.reads,writes=c.writes))
        ref = states["scalar"]
        for mode in available():
            if any(bytes(x)!=bytes(y) for x,y in zip(ref,states[mode])):
                raise AssertionError(f"V59 state mismatch in {mode} at interval {rep}")
    out = {}
    for name,data in samples.items():
        ms = median(r["wall_ms"] for r in data)
        out[name] = dict(ms=ms,ticks_s=1000/ms,worst=1000/max(r["wall_ms"] for r in data),
                         speedup=median(x["wall_ms"]/y["wall_ms"] for x,y in zip(samples["v58"],data)),
                         samples=data)
    return dict(n=n,results=out)


def chunk_probe(seed=59):
    rng = Random(seed)
    old_bank,new_bank = Chunks58(seed),Chunks59(seed)
    diff = []
    for _ in range(512):
        x = [rng.gauss(0,1) for _ in range(32)]
        a,v = old_bank.respond(x)
        b,w = new_bank.respond(x)
        diff.append((a!=b,abs(v-w)))
    return dict(count=len(diff),changed=sum(p for p,_ in diff),max_delta=max(x for _,x in diff))


def evaluate(n=100000,repeats=7,seeds=range(5100,5104)):
    from diagnose_v58 import compare
    print("V58 / V59",n,flush=True)
    timings = bench(n,repeats)
    trials = [compare(seed,dict(v58=old(seed),packed=fresh(seed,flags=0),
                                pade=fresh(seed,flags=1),v59=fresh(seed))) for seed in seeds]
    summary = {}
    for name in trials[0]["results"]:
        pairs = [(x,y) for t in trials for x,y in zip(t["results"]["v58"],t["results"][name])]
        summary[name] = dict(turns=2*len(pairs),different=sum(x[k]!=y[k] for x,y in pairs
                             for k in ("text","outcome")),mean_error=mean(y["error"] for x,y in pairs),
                             hits=sum(y["text"]==y["target"] for x,y in pairs),
                             max_activity_delta=max(abs(x["activity"]-y["activity"]) for x,y in pairs))
    return dict(version=59,selected=NAMES[select("auto")],timings=timings,trials=trials,
                summary=summary,tanh={k:tanh_error(k) for k in available()},chunks=chunk_probe())


if __name__=="__main__":
    report=evaluate()
    Path("mara_v59.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(report["summary"])

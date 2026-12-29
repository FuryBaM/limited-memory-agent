"""Paired V60 probes. Topic indices live exclusively in the experiment."""
import ctypes as C
import json
from pathlib import Path
from random import Random
from statistics import mean,median
from time import perf_counter_ns
from array import array

from diagnose_v49 import status
from diagnose_v58 import fixture
from diagnose_v59 import fresh as baseline
from mara.chunks57 import unit,score
from mara.dialogue51 import HypothesisField
from mara.dialogue55 import select,NAMES,available
from mara.dialogue56 import Rhythm
from mara.dialogue58 import control,check
from mara.dialogue59 import Chunks59,convert,native59
from mara.dialogue60 import Chunks60,Core60,MODES
from mara.metabolism import MetabolicConfig

NAMES60 = ("V59",*MODES)
PHRASES = [
        ("река течёт", "вода в реке", "плавать в реке", "река разлилась", "лодка у берега"),
        ("собака лает", "гулять с собакой", "собака ест", "собака бежит", "щенок виляет хвостом"),
        ("читать книгу", "книга на столе", "открыть книгу", "книга упала", "роман о путешествиях"),
        ("поезд прибыл", "билет на поезд", "поезд уехал", "поезд задержали", "вагоны у перрона"),
        ("печь хлеб", "хлеб в печи", "нарезать хлеб", "хлеб остыл", "булка из пекарни"),
        ("звезда в небе", "яркая звезда", "звёзды светят", "звезда погасла", "созвездие над горизонтом"),
    ]


def fresh(seed=42,precision="int4_sr",**kw):
    return Core60(seed=seed,precision=precision,backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def bank(mode,seed,hold):
    return (Chunks59(seed,hold=hold) if mode=="V59" else
            Chunks60(seed,variant=mode,hold=hold))


def clear(model):
    if isinstance(model,Chunks60):
        model.reset()
    else:
        model.cooldown[:] = [0]*len(model.cooldown)


def rates(model,groups):
    clear(model)
    ids = [[model.respond(x)[0] for x in g] for g in groups]
    def rate(j,same):
        return mean(g[j]==h[i] for a,g in enumerate(ids) for b,h in enumerate(ids)
                    if (a==b)==same for i in range(3))
    return dict(known=rate(3,True),other_known=rate(3,False),
                novel=rate(4,True),other=rate(4,False),
                used=len(set(i for g in ids for i in g)))


def language(mode,seed,hold,groups,make_bank=bank):
    # V57 wording, 10 passes of the original shuffled training phrases.
    model = make_bank(mode,seed,hold)
    training = [x for g in groups for x in g[:3]]
    rng = Random(seed)
    for _ in range(10):
        for x in rng.sample(training,len(training)):
            model.respond(x,True)
    result = {"cold":rates(model,groups)}
    start = model.weights.raw,model.control.rng
    order = rng.sample(range(len(groups)),len(groups))
    # Exact same inputs and episode order in each arm. A random cyclic
    # shift gives a one-to-one wrong-context assignment without fixed points.
    displacement = rng.randrange(1,len(order))
    for arm in ("left","right","shuffled_left","shuffled_right"):
        model.weights.raw,model.control.rng = start
        for t,i in enumerate(order):
            clear(model)
            j = order[(t+displacement)%len(order)] if arm.startswith("shuffled") else i
            context,target = groups[j][:3],groups[i][4:]
            episode = context+target if arm.endswith("left") else target+context
            for x in episode:
                model.respond(x,True)
        # No context, no eligibility, no refractory or previous winner at test.
        result[arm] = rates(model,groups)
    return result


def synthetic(mode,seed,hold,make_bank=bank):
    rng = Random(1000+seed)
    centers = [unit(rng.gauss(0,1) for _ in range(32)) for _ in range(6)]
    def sample(i):
        return unit(v+rng.gauss(0,.13) for v in centers[i])
    test = [(i,sample(i)) for i in range(6) for _ in range(20)]
    model = make_bank(mode,seed,hold)
    for _ in range(360):
        model.respond(sample(rng.randrange(6)),True)
    clear(model)
    return score(model,test)


def probe(seeds,hold):
    encode = HypothesisField(baseline(),"A","").encode
    groups = [[encode(x) for x in g] for g in PHRASES]
    results = {}
    for mode in NAMES60:
        trials = [dict(seed=seed,synthetic=synthetic(mode,seed,hold),
                       **language(mode,seed,hold,groups)) for seed in seeds]
        avg = {k:{m:mean(t[k][m] for t in trials) for m in trials[0][k]}
               for k in trials[0] if k!="seed"}
        results[mode] = dict(avg=avg,trials=trials)
    return results


def rest_speed(n,repeats,extra=None,label="D",depth_kernel=None,noise_gain=False):
    rows,blocks,basis=fixture(n)
    convert(blocks)
    rng=Random(571)
    noise=array("d",(rng.uniform(-.055,.055) for _ in range(n*10)))
    fn=native59().mara_rest59
    c=control(571,16,2)
    s=Rhythm(energy=.9,persistence=.95,spread=1,plasticity=1,replay=1,enabled=1)
    args=(select("auto"),10,n,C.byref(s),rows,noise.buffer_info()[0],C.byref(c),3)
    depths = (C.c_float*10)()
    decay_args = (10,depths) if depth_kernel else (10,)
    gains = (C.c_float*10)()
    extra_args = (depths,gains) if noise_gain else (depths,)
    options = dict(gains=gains) if noise_gain else {}
    samples={"V59":[],label:[]}
    b=extra if extra is not None else bank("D",42,2)
    for i in range(repeats+1):
        snapshot=[(obj,bytes(obj)) for obj in (rows,blocks,s,c)]
        b.respond([1.]*32,True)
        for mode in (("V59",label) if i%2 else (label,"V59")):
            for obj,buf in snapshot:
                C.memmove(C.addressof(obj),buf,len(buf))
            start=perf_counter_ns()
            rc=depth_kernel(*args,*extra_args) if depth_kernel and mode==label else fn(*args)
            if mode==label:
                b.decay(*decay_args,**options)
            ms=(perf_counter_ns()-start)/1e7
            check(rc)
            if i:
                samples[mode].append(ms)
    ratios=[d/v for d,v in zip(samples[label],samples["V59"])]
    # Isolate the incremental work from scheduler noise on the large fixture.
    decay_us=[]
    for _ in range(500):
        b.respond([1.]*32,True)
        start=perf_counter_ns()
        b.decay(*decay_args,**options)
        decay_us.append((perf_counter_ns()-start)/1000)
    return dict(n=n,samples_ms=samples,decay_10_ticks_us=median(decay_us),paired_overhead_pct=100*(median(ratios)-1),
                ticks_s={k:1000/median(v) for k,v in samples.items()})


def costs():
    # A separate test for input events. V59 had no bank in the live policy.
    rng=Random(601)
    vectors=[unit(rng.gauss(0,1) for _ in range(32)) for _ in range(256)]
    times={m:[] for m in NAMES60}
    for rep in range(10):
        offset=rep%len(NAMES60)
        for m in NAMES60[offset:]+NAMES60[:offset]:
            b=bank(m,57,2)
            start=perf_counter_ns()
            for x in vectors:
                b.respond(x,True)
            times[m].append((perf_counter_ns()-start)/1000/len(vectors))
    hear={m:[] for m in ("V59","D")}
    different=0
    phrases=[phrase for g in PHRASES for phrase in g[:3]]
    for seed in range(4):
        models={"D":fresh(seed),"V59":baseline(seed)}
        for i,x in enumerate(phrases*2):
            outs=[]
            for m in (("D","V59") if i%2 else ("V59","D")):
                c=models[m]
                start=perf_counter_ns()
                turn=c.hear(x)
                hear[m].append((perf_counter_ns()-start)/1e6)
                outs.append(turn.text)
                c.advance(.1)
            different+=outs[0]!=outs[1]
    return dict(input_us={k:median(v) for k,v in times.items()},
                hear_ms={k:median(v) for k,v in hear.items()},different=different,
                turns=len(hear["D"]))


def evaluate(n=100000,repeats=7,seeds=range(10)):
    seeds=list(seeds)
    print("Покой",n,flush=True)
    timing=rest_speed(n,repeats)
    print("Проверка переноса",flush=True)
    probes={str(h):probe(seeds,h) for h in (2,0)}
    print("Диалог",flush=True)
    return dict(version=60,selected=NAMES[select("auto")],timing=timing,costs=costs(),
                phrases=PHRASES,probes=probes)


if __name__=="__main__":
    report=evaluate()
    Path("mara_v60.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(report["costs"])

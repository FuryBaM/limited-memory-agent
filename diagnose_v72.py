"""Paired 2x2x2x3 experiment on a fixed stream of observations."""
import json
from itertools import product
from math import log, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, stdev
from time import perf_counter_ns, process_time_ns

from diagnose_v71 import MetabolicConfig, select, NAMES, available, status
from mara.chunks57 import unit
from mara.dialogue64 import entropy_words
from mara.dialogue72 import Core72

NOISE = ("off","seeded","entropy")
GRID = tuple(product((0,1),(0,1),(0,1),NOISE))
WIDTH, JOBS, LENGTH = 8,32,6
STEPS = JOBS*LENGTH
AMP = .14


def fresh(seed=42,precision="int4_sr",**kw):
    return Core72(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def name(cfg):
    a,h,s,n = cfg
    return f"A{a}H{h}S{s}-{n}"


def diversity(winners):
    if not winners or any(type(i)!=int or not 0<=i<WIDTH for i in winners):
        raise ValueError("invalid winner series")
    counts = [winners.count(i) for i in range(WIDTH)]
    p = [x/len(winners) for x in counts]
    entropy = -sum(x*log(x) for x in p if x)/log(WIDTH)
    gini = sum(abs(a-b) for a in p for b in p)/(2*WIDTH)
    # Lag-one cosine of the centered one-hot sequence. Invariant to code labels.
    norm = sum(x*x for x in p)
    num = sum((a==b)-p[a]-p[b]+norm for a,b in zip(winners,winners[1:]))
    q = [1-2*p[x]+norm for x in winners]
    den = sqrt(sum(q[1:])*sum(q[:-1]))
    return dict(entropy=entropy,gini=gini,unused=counts.count(0)/WIDTH,
                lag1=num/den if den else None)


def stimuli(seed):
    rng = Random(72000+seed)
    centers = [unit(rng.gauss(0,1) for _ in range(32)) for _ in range(8)]
    def sample(i):
        return unit(x+.065*rng.gauss(0,1) for x in centers[i])
    train = [sample(i) for _ in range(5) for i in range(8)]
    probes = [(i,sample(i)) for _ in range(6) for i in range(8)]
    labels = [0,0,0,1,2,3,4,5]*4
    rng.shuffle(labels)
    arrivals = [(i,rng.uniform(.3,1.),[sample(i) for _ in range(LENGTH)]) for i in labels]
    return train,probes,arrivals


def probe(bank,probes):
    return [bank.respond(v,isolated=True)[0] for _,v in probes]


def separation(probes,winners):
    # Same-class agreement minus different-class collisions. Collapse scores zero.
    same,other = [],[]
    for i,(label,_) in enumerate(probes):
        for j in range(i):
            (same if probes[j][0]==label else other).append(winners[i]==winners[j])
    return mean(same)-mean(other)


def trial(seed,cfg,tape,inputs):
    asynchronous,inhibit,sr,noise = cfg
    c = fresh(seed,attention="plastic" if asynchronous else "serial",mode="off",
              stochastic=bool(sr),regime="fatigue" if inhibit else "off")
    c.hear("старт")
    b = c.bank("A")
    train,probes,arrivals = inputs
    for x in train:
        b.respond(x,True)
    initial = probe(b,probes)
    if noise=="seeded":
        tape = Random(720000+seed).randbytes(WIDTH*STEPS)
    if len(tape)!=WIDTH*STEPS:
        raise ValueError("wrong noise tape size")
    amp = AMP*int(noise!="off")
    drive = [tuple(amp*(x/127.5-1) for x in tape[j:j+WIDTH])
             for j in range(0,len(tape),WIDTH)]
    # All tasks have the same real forecast cost; labels stay outside the core.
    for s in range(8):
        c.choose(s,[0])
        c.settle((s+1)%8,(s+1)/8,0.)
    winners,waits = [],[]
    switches = 0
    energy = 0.
    cpu,wall = process_time_ns(),perf_counter_ns()
    for i in range(STEPS):
        if i%(4*LENGTH)==0:
            for j in range(i//LENGTH,i//LENGTH+4):
                key = c.signal(j%8,0,LENGTH,arrivals[j][1])
                if key!=j+1:
                    raise RuntimeError("queue overflow or unexpected internal job")
        c.advance(.1)
        job = c.jobs[c.running]
        if job.last!=c.ticks:
            raise RuntimeError("energy starvation")
        index,k = job.number-1,job.progress-1
        # Noise is paired by observation, not by dispatch order.
        winner,_ = b.observe_vector(arrivals[index][2][k],drive[index*LENGTH+k])
        winners.append(winner)
        if job.done:
            waits.append(job.first-job.born-1)
            switches += job.switches
            energy += job.cost
            c.release(job.number)
    cpu = (process_time_ns()-cpu)/1e6
    wall = (perf_counter_ns()-wall)/1e6
    after = probe(b,probes)
    return dict(**diversity(winners),wait=mean(waits),max_wait=max(waits),switches=switches,
                energy=energy,retention=mean(a==z for a,z in zip(initial,after)),
                before=separation(probes,initial),after=separation(probes,after),
                peak=c.memory.peak,cpu_ms=cpu,wall_ms=wall),winners,b.weights.raw


def metrics(rows):
    result = {}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = (median if key.endswith("_ms") else mean)(values) if values else None
    return result


def effects(groups):
    """Paired marginal differences. Independent unit = seed, not tick."""
    contrasts = dict(attention={0:(0,1)},fatigue={1:(0,1)},rounding={2:(0,1)},
                     seeded_off={3:("off","seeded")},entropy_off={3:("off","entropy")},
                     entropy_seeded={3:("seeded","entropy")},
                     attention_fatigue={0:(0,1),1:(0,1)},
                     fatigue_noise={1:(0,1),3:("off","entropy")})
    result = {}
    for label,axes in contrasts.items():
        pairs = []
        for cfg in GRID:
            if all(cfg[i]==v[0] for i,v in axes.items()):
                terms = []
                for bits in product((0,1),repeat=len(axes)):
                    other = list(cfg)
                    for i,bit in zip(axes,bits):
                        other[i] = axes[i][bit]
                    terms.append(((-1)**bits.count(0),groups[name(other)]["trials"]))
                pairs.append(terms)
        result[label] = {}
        for key in pairs[0][0][1][0]:
            delta = []
            for j in range(len(pairs[0][0][1])):
                if all(rows[j][key] is not None for terms in pairs for _,rows in terms):
                    delta.append(mean(sum(sign*rows[j][key] for sign,rows in terms) for terms in pairs))
            if delta:
                result[label][key] = dict(mean=mean(delta),n=len(delta),
                    se=stdev(delta)/sqrt(len(delta)) if len(delta)>1 else None)
    return result


def evaluate(seeds=range(40),replay=None):
    seeds = list(seeds)
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("need unique seeds")
    rows = {name(cfg):[] for cfg in GRID}
    tapes = {}
    checks = 0
    for seed in seeds:
        if replay is None:
            tape,hardware = entropy_words(STEPS)
            tapes[str(seed)] = dict(raw=tape.hex(),rdseed=hardware)
        else:
            src = tapes[str(seed)] = replay[str(seed)]
            tape = bytes.fromhex(src["raw"])
            if type(src["rdseed"])!=int or not 0<=src["rdseed"]<=STEPS:
                raise ValueError("bad entropy metadata")
        inputs = stimuli(seed)
        order = list(GRID)
        Random(seed+73000).shuffle(order)
        for cfg in order:
            r,w,b = trial(seed,cfg,tape,inputs)
            rows[name(cfg)].append(r)
            if cfg==(1,1,1,"entropy"):
                other,y,z = trial(seed,cfg,bytes.fromhex(tapes[str(seed)]["raw"]),inputs)
                if (w,b)!=(y,z) or any(r[k]!=other[k] for k in r if not k.endswith("_ms")):
                    raise AssertionError("tape replay mismatch")
                checks += 1
        if len(tapes)%5==0:
            print(len(tapes),"/",len(seeds),flush=True)
    groups = {k:dict(avg=metrics(v),peak=max(r["peak"] for r in v),trials=v) for k,v in rows.items()}
    return dict(version=72,seeds=seeds,selected=NAMES[select("auto")],steps=STEPS,
                amplitude=AMP,tapes=tapes,checks=checks,groups=groups,effects=effects(groups))


if __name__=="__main__":
    Path("mara_v72.json").write_text(json.dumps(evaluate(),allow_nan=False,separators=(",",":")),encoding="utf8")

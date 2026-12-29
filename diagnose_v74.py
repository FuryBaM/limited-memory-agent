"""Identical stimuli, one initial checkpoint, three sources of rank noise."""
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean, multimode, pstdev
from tempfile import TemporaryDirectory

from diagnose_v73 import (MetabolicConfig, NAMES, select, available, status, stimuli,
                          probe, separation, LENGTH)
from mara.dialogue74 import Core74

GROUPS = ("shared","independent","live")
PHASE = 8
STAGES = ("initial","response","focus","return","rest","common")


def fresh(seed=42,precision="int4_sr",**kw):
    return Core74(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def prepare(path,seed):
    c = fresh(seed,regulation="fixed",mode="off",initiation=0.)
    c.hear("старт")
    bank = c.bank("A")
    train,probes,arrivals = stimuli(seed)
    for x in train:
        bank.respond(x,True)
    codes = [multimode([bank.respond(x,isolated=True)[0] for x in train[i::8]])[0]
             for i in range(8)]
    c.regulator.mode = "adaptive"
    for s in range(8):
        c.choose(s,[0])
        c.settle((s+1)%8,(s+1)/8,0.)
    c.save(path)
    rng = Random(74000+seed)
    pairs = [rng.sample(arrivals,4) for _ in range(3*PHASE//2)]
    return codes,probes,pairs,arrivals


def dispatch(c,levels):
    keys = [c.signal(i,0,LENGTH,a) for i,a in enumerate(levels)]
    if None in keys:
        raise RuntimeError("full queue")
    order = []
    for _ in range(len(keys)*LENGTH):
        c.advance(.1)
        j = c.jobs[c.running]
        if j.last!=c.ticks or c.running not in keys:
            raise RuntimeError("unexpected task")
        order.append(j.state)
    return keys,order


def attention(seed,weights):
    # Transplant only the slow coordinates. No probes, learning or random inputs.
    c = fresh(seed,mode="off",regulation="fixed",rank_mode="off",initiation=0.)
    c.regulator.weights = weights.copy()
    schedule,waits,switches = [],[],0
    for levels in ((.5,.5,.5,.5),(.9,.6,.4,.3),(.45,.5,.7,.85),(.6,.3,.9,.5)):
        keys,order = dispatch(c,levels)
        schedule.extend(order)
        for key in keys:
            j = c.release(key)
            waits.append(j.first-j.born-1)
            switches += j.switches
    return dict(schedule=schedule,wait=mean(waits),switches=switches)


def trial(path,world,group,index,seed):
    codes,probes,pairs,arrivals = world
    c = Core74.load(path,backend="py")
    b = c.bank("A")
    c.set_rank("live" if group=="live" else "seeded", index+1 if group=="independent" else 0)
    states = [probe(b,probes)]
    for step in range(3*PHASE):
        tasks = pairs[step//2]
        keys,_ = dispatch(c,[a for _,a,_ in tasks])
        # Observe in world order, never in the order chosen by the scheduler.
        for key,(label,_,vectors) in zip(keys,tasks):
            hits = sum(b.respond(x,True)[0]==codes[label] for x in vectors)
            j = c.jobs[key]
            wait = j.first-j.born-1
            timing = LENGTH/(j.last-j.first+1) if PHASE<=step<2*PHASE else 1/(1+wait/4)
            benefit = .65*timing+.35*hits/LENGTH
            c.resolve(key,benefit,1-benefit)
        if (step+1)%PHASE==0:
            states.append(probe(b,probes))
    c.set_rank("off")
    b.stochastic = c.stochastic = False
    c.regulator.mode = "fixed"
    c.advance(60.)
    states.append(probe(b,probes))
    for _,_,vectors in arrivals:
        for x in vectors:
            b.respond(x,True)
    states.append(probe(b,probes))
    return dict(states=states,weights=c.regulator.weights,peak=c.memory.peak,
                hardware=c.rank.hardware,fallback=c.rank.fallback,
                separation=[separation(probes,s) for s in states],
                **attention(seed,c.regulator.weights))


def disagreement(rows):
    # Exact fraction of unequal outputs across unordered pairs and positions.
    n = len(rows)
    return mean(1-sum(v*(v-1) for v in Counter(col).values())/(n*(n-1))
                for col in zip(*rows))


def grouping(row):
    # Invariant under any permutation of the eight prototype IDs.
    return [a==b for i,a in enumerate(row) for b in row[:i]]


def persistence(before,after):
    # Compare each individual with itself and every other individual across time.
    n = len(before)
    same = sum(x==y for a,b in zip(before,after) for x,y in zip(a,b))
    matches = sum(count*Counter(b)[key] for a,b in zip(zip(*before),zip(*after))
                  for key,count in Counter(a).items())
    size = n*len(before[0])
    return dict(own=same/size,other=(matches-same)/(size*(n-1)))


def summarize(rows):
    stages = list(zip(*(r["states"] for r in rows)))
    schedules = [r["schedule"] for r in rows]
    return dict(persistence=persistence(stages[3],stages[-1]),
                structural_persistence=persistence([grouping(x) for x in stages[3]],
                                                   [grouping(x) for x in stages[-1]]),
                disagreement=[disagreement(stage) for stage in stages],
                grouping=[disagreement([grouping(s) for s in stage]) for stage in stages],
                separation=[mean(v) for v in zip(*(r["separation"] for r in rows))],
                schedule_disagreement=disagreement(schedules),
                unique_schedules=len(set(map(tuple,schedules))),
                peak=max(r["peak"] for r in rows),
                hardware=sum(r["hardware"] for r in rows),fallback=sum(r["fallback"] for r in rows),
                weight_sd=[pstdev(col) for col in zip(*(r["weights"] for r in rows))],
                wait=[r["wait"] for r in rows],switches=[r["switches"] for r in rows],
                weights=[r["weights"] for r in rows])


def evaluate(n=100,seed=42):
    if type(n)!=int or n<2:
        raise ValueError("need at least two replicas")
    groups = {}
    with TemporaryDirectory() as td:
        path = Path(td)/"initial.json"
        world = prepare(path,seed)
        initial = None
        for group in GROUPS:
            rows = []
            for i in range(n):
                row = trial(path,world,group,i,seed)
                initial = initial or row["states"][0]
                if row["states"][0]!=initial or (group=="shared" and rows and row!=rows[0]):
                    raise AssertionError("non-identical controls")
                rows.append(row)
                if (i+1)%20==0:
                    print(group,i+1,"/",n,flush=True)
            groups[group] = summarize(rows)
    return dict(version=74,n=n,seed=seed,selected=NAMES[select("auto")],stages=STAGES,
                batches=3*PHASE,per_clone=3*PHASE*4*LENGTH,groups=groups)


if __name__=="__main__":
    Path("mara_v74.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

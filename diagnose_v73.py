"""Paired online metaplasticity trial with unannounced changes in task cost."""
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev, multimode
from time import process_time

from diagnose_v72 import (MetabolicConfig, select, NAMES, available, status, stimuli,
                          probe, separation, diversity, LENGTH)
from mara.dialogue73 import Core73, MODES

PHASES = ("response","focus","return")
BATCHES = 16


def fresh(seed=42,precision="int4_sr",**kw):
    return Core73(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def trial(seed,mode):
    c = fresh(seed,regulation="fixed",mode="off")
    c.hear("старт")
    b = c.bank("A")
    train,probes,arrivals = stimuli(seed)
    for x in train:
        b.respond(x,True)
    # Only training examples define the reference code. Holdout is never rewarded.
    codes = [multimode([b.respond(x,isolated=True)[0] for x in train[i::8]])[0]
             for i in range(8)]
    initial = probe(b,probes)
    c.regulator.mode = mode  # identical initial prototypes and reference codes in all arms
    for s in range(8):
        c.choose(s,[0])
        c.settle((s+1)%8,(s+1)/8,0.)
    rng = Random(73000+seed)
    trace = []
    start = process_time()
    for step in range(BATCHES*len(PHASES)):
        if step%2==0:
            tasks = rng.sample(arrivals,4)
        params = c.controls()
        jobs = {c.signal(i,0,LENGTH,a):(label,vec) for i,(label,a,vec) in enumerate(tasks)}
        if None in jobs:
            raise RuntimeError("queue exhausted")
        hits = dict.fromkeys(jobs,0)
        winners = []
        for _ in range(LENGTH*4):
            c.advance(.1)
            j = c.jobs[c.running]
            if j.last!=c.ticks:
                raise RuntimeError("starved job")
            label,x = jobs[j.number]
            winner,_ = b.respond(x[j.progress-1],True)
            hits[j.number] += winner==codes[label]
            winners.append(winner)
        waits,costs,rewards,errors = [],[],[],[]
        for key in jobs:
            j = c.jobs[key]
            wait = j.first-j.born-1
            waits.append(wait)
            costs.append(j.cost)
            # Only the environment knows whether first service or continuity matters.
            timing = (LENGTH/(j.last-j.first+1) if BATCHES<=step<2*BATCHES else 1/(1+wait/4))
            benefit = .65*timing+.35*hits[key]/LENGTH
            harm = 1-benefit
            s = c.sources[j.state]
            errors.append((abs(s.good-benefit)+abs(s.bad-harm))/2)
            rewards.append(benefit-1.25*harm)
            c.resolve(key,benefit,harm)
        trace.append(dict(wait=mean(waits),energy=sum(costs),utility=mean(rewards),
                          error=mean(errors),score=c.regulator.previous,gini=diversity(winners)["gini"],
                          accuracy=sum(hits.values())/(4*LENGTH),
                          **dict(zip(("hold","age","noise","inhibition"),params))))
    elapsed = process_time()-start
    final = probe(b,probes)
    return dict(trace=trace,weights=c.regulator.weights,peak=c.memory.peak,cpu_ms=elapsed*1000,
                retention=mean(x==y for x,y in zip(initial,final)),
                before=separation(probes,initial),after=separation(probes,final))


def evaluate(seeds=range(20)):
    seeds = list(seeds)
    if len(seeds)<2 or len(set(seeds))!=len(seeds):
        raise ValueError("need at least two distinct seeds")
    runs = {k:[] for k in MODES}
    for i,seed in enumerate(seeds):
        for k in Random(73+seed).sample(MODES,len(MODES)):
            runs[k].append(trial(seed,k))
        if (i+1)%5==0:
            print(i+1,"/",len(seeds),flush=True)
    groups = {}
    for k,rows in runs.items():
        series = {key:[mean(r["trace"][i][key] for r in rows)
                       for i in range(len(rows[0]["trace"]))] for key in rows[0]["trace"][0]}
        summary = {key:mean(r[key] for r in rows) for key in ("cpu_ms","retention","before","after")}
        groups[k] = dict(series=series,peak=max(r["peak"] for r in rows),**summary,
                         weights=[r["weights"] for r in rows])
    comparisons = {}
    for k in ("fixed","explore"):
        pairs = {}
        for i,label in enumerate((*PHASES,"all")):
            window = slice(i*BATCHES,(i+1)*BATCHES) if label!="all" else slice(None)
            delta = [mean(x["score"]-y["score"] for x,y in zip(a["trace"][window],b["trace"][window]))
                     for a,b in zip(runs["adaptive"],runs[k])]
            pairs[label] = dict(mean=mean(delta),se=stdev(delta)/len(delta)**.5,
                                wins=sum(x>0 for x in delta),delta=delta)
        comparisons[k] = pairs
    return dict(version=73,seeds=seeds,selected=NAMES[select("auto")],batches=BATCHES,
                groups=groups,comparisons=comparisons)


if __name__=="__main__":
    Path("mara_v73.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

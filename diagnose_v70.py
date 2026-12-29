"""Paired streaming workloads for bounded cooperative attention."""
import json
from math import ceil, exp
from pathlib import Path
from random import Random
from statistics import mean
from diagnose_v69 import MetabolicConfig, select, NAMES, available, status
from mara.dialogue65 import GAMMA
from mara.dialogue70 import Core70, MODES, SWITCH

TICKS = 360
CASES = ("steady","bursts","reversal")


def fresh(seed=42,precision="int4_sr",**kw):
    return Core70(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def prepared(seed=42,attention="plastic"):
    c = fresh(seed,attention=attention,mode="off")
    # Teach a ring once through the real action/outcome interface.
    for s in range(8):
        c.choose(s,[0])
        c.settle((s+1)%8,(s+1)/8,(7-s)/8)
    return c


def reference(state,horizon):
    indices = [(state+i)%8 for i in range(horizon)]
    return (sum(GAMMA**i*(s+1)/8 for i,s in enumerate(indices)),
            sum(GAMMA**i*(7-s)/8 for i,s in enumerate(indices)))


def stream(seed,case):
    rng = Random(seed+70000)
    order = rng.sample(range(8),8)
    events = [[] for _ in range(TICKS)]
    for t in range(TICKS-30):
        amount = (6 if t%30==0 else 0) if case=="bursts" else int(t%(7 if case=="steady" else 5)==0)
        for _ in range(amount):
            s = rng.randrange(8)
            horizon = rng.randint(2,9)
            good = order[s]<4
            if case=="reversal" and t>=TICKS//2:
                good = not good
            strength = .15+.65*rng.random()+.2*good
            events[t].append((s,horizon,strength,good))
    return events


def trial(seed,case,mode):
    c = prepared(seed,mode)
    events = stream(seed,case)
    jobs,labels = [],{}
    timeline = []
    rejected = 0
    for arrivals in events:
        for s,horizon,strength,good in arrivals:
            key = c.signal(s,0,horizon,strength)
            if key is None:
                rejected += 1
                continue
            jobs.append(c.jobs[key])
            labels[key] = good
        c.advance(.1)
        j = c.jobs.get(c.running)
        timeline.append(j.number if j and j.last==c.ticks else 0)
        if j and j.done:
            useful = labels[j.number]
            result = c.resolve(j.number,float(useful),float(not useful))
            correct = reference(j.state,j.horizon)
            if max(abs(a-b) for a,b in zip(result,correct))>1e-10:
                raise AssertionError("continuation diverged")
    total = len(jobs)+rejected
    waits = sorted([(j.first or TICKS+1)-1-j.born for j in jobs]+[TICKS]*rejected)
    done = [j for j in jobs if j.done]
    switched = sum(j.switches for j in jobs)
    spent = sum(j.cost for j in jobs)
    interrupted = [j for j in jobs if j.resumes or (j.progress and not j.done and j is not c.jobs.get(c.running))]
    payoff = sum((1. if labels[j.number] else -.25)*exp(-(j.last-j.born)/24)
                 for j in done)
    return dict(seed=seed,signals=total,rejected=rejected,completed=len(done)/total,
                started=sum(j.first>0 for j in jobs)/total,wait=mean(waits),
                p95=waits[ceil(.95*total)-1],switches=switched,switch_cost=switched*SWITCH,
                interrupted=len(interrupted),resumed=sum(j.resumes>0 for j in jobs),
                finished_resumed=sum(j.done and j.resumes>0 for j in jobs),
                energy=spent,net=(payoff-spent)/total,peak=c.memory.peak),timeline


def evaluate(seeds=range(40)):
    seeds = list(seeds)
    scenarios = {}
    for case in CASES:
        print(case,len(seeds),flush=True)
        runs = scenarios[case] = {}
        for mode in MODES:
            pairs = [trial(seed,case,mode) for seed in seeds]
            rows = [r for r,_ in pairs]
            avg = {k:mean(r[k] for r in rows) for k in rows[0] if k!="seed"}
            runs[mode] = dict(avg=avg,trials=rows,peak=max(r["peak"] for r in rows),
                              timeline=pairs[0][1])
        runs["plastic"]["wins"] = {k:sum(a["net"]>b["net"] for a,b in zip(
            runs["plastic"]["trials"],runs[k]["trials"])) for k in MODES[:-1]}
    return dict(version=70,seeds=seeds,selected=NAMES[select("auto")],
                ticks=TICKS,scenarios=scenarios)


if __name__=="__main__":
    Path("mara_v70.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

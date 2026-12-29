"""Paired V65 controls and learned V66 planning costs."""
import json
from pathlib import Path
from statistics import mean, stdev

from diagnose_v65 import (Routes, fresh as baseline, Chunks64, MetabolicConfig,
                          PRICE, LOSS, select, NAMES, available, status)
from mara.dialogue66 import Core66

POLICIES = ("plan","adaptive","untrained","learned")
CASES = {"quiet":(0.,0.,PRICE),"both":(.3,.18,PRICE),"expensive":(.3,.18,.02)}


def fresh(seed=42,precision="int4_sr",**kw):
    return Core66(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def avg(rows):
    return {key:mean(r[key] for r in rows) for key in rows[0]}


def series(policy,seed,amp,slip,price,period=60,*,agent=None,monitor=None):
    if agent is not None:
        c = agent
    elif policy in ("plan","adaptive"):
        c = baseline(seed,policy=policy,price=price,mode="off")
    else:
        c = fresh(seed,learn_depth=policy=="learned",price=price,mode="off")
    env = Routes(seed,period,slip)
    drive = Chunks64(seed,mode="seeded",amplitude=amp,stream="actions")
    noise = drive.decay(3*period,capture=True)
    rows = []
    for i in range(3*period):
        obs = env.reset()
        root = env.stage==0
        first = None
        while obs:
            d = c.choose(*obs,drive=noise[8*i:8*i+8])
            first = first or d
            obs,g,h = env.step(d.action)
            c.settle(obs[0] if obs else None,g,h)
            c.advance(.1)
        if root:
            rows.append((i,dict(net=g-LOSS*h-first.cost,benefit=g,harm=h,
                                depth=first.depth,cost=first.cost,work=first.work,
                                skip=float(first.work==0),energy=c.energy,
                                gain=getattr(c,"regulation",{}).get("gain",1.))))
            if monitor is not None:
                rows[-1][1].update(monitor(c,first,g,h))
    early = [r for i,r in rows if i>=period and i%period<period//4]
    trial = dict(seed=seed,peak=c.memory.peak,avg=avg([r for _,r in rows]),
                 early=avg(early),first=avg([r for _,r in rows[:25]]),
                 last=avg([r for _,r in rows[-25:]]))
    if agent is None and isinstance(c,Core66):
        trial["estimates"] = c.dump_internal()["estimates"]
    return trial,rows


def compare(a,b):
    diff = [x["avg"]["net"]-y["avg"]["net"] for x,y in zip(a,b)]
    return dict(delta=mean(diff),wins=sum(x>1e-9 for x in diff),
                losses=sum(x< -1e-9 for x in diff),
                se=stdev(diff)/len(diff)**.5 if len(diff)>1 else None)


def evaluate(seeds=range(40)):
    seeds = list(seeds)
    results = {}
    for case,setting in CASES.items():
        print(case,len(seeds),flush=True)
        runs = results[case] = {}
        for policy in POLICIES:
            trials = []
            buckets = [[] for _ in range(18)]
            for seed in seeds:
                trial,rows = series(policy,seed,*setting)
                trials.append(trial)
                for i,r in rows:
                    buckets[i//10].append(r)
            runs[policy] = dict(trials=trials,peak=max(t["peak"] for t in trials),
                                curve=[avg(b) if b else None for b in buckets],
                                **{k:avg([t[k] for t in trials])
                                   for k in ("avg","early","first","last")})
        runs["learned"]["paired"] = {k:compare(runs["learned"]["trials"],runs[k]["trials"])
                                     for k in POLICIES[:-1]}
    return dict(version=66,selected=NAMES[select("auto")],seeds=seeds,settings=CASES,
                scenarios=results)


if __name__=="__main__":
    Path("mara_v66.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

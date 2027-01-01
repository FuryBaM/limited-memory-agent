"""Counterfactual load, energy and source choices in a symbolic microworld."""
from copy import deepcopy
from dataclasses import replace
import json
from math import dist
from pathlib import Path
from random import Random
from statistics import mean
from mara.curiosity91 import Learner,N,K

SOURCES = ("repeat","stable","noise","gradual")
IDS = "ABCD"
MODES = ("progress","frozen","free","matched")


class World:
    def __init__(self,seed,matched=False):
        self.matched = matched
        rng = Random(seed)
        self.truth = [rng.randrange(K) for _ in range(N)]
        self.roles = dict(zip(IDS,rng.sample(SOURCES,4)))
        self.series = {r:Random(10000+seed*4+i) for i,r in enumerate(SOURCES)}
        self.count = dict.fromkeys(SOURCES,0)

    def next(self,sid):
        source = self.roles[sid]
        rng = self.series[source]
        n = self.count[source]
        self.count[source] += 1
        if source=="repeat":
            x = rng.randrange(4)
        elif source=="gradual":
            x = 16+rng.randrange(min(12,2+n//10))
        elif self.matched:
            # Equal-size novel vocabularies and equal exposure to interference.
            x = rng.randrange(4,16 if source=="stable" else 28)
        else:
            x = rng.randrange(16)
        return x,rng.randrange(K) if source=="noise" else self.truth[x]


def start(seed,mode="progress"):
    world = World(seed,matched=mode=="matched")
    c = Learner(IDS,seed+3000,mode!="frozen",float(mode!="free"))
    for _ in range(8):
        for x in range(4):
            c.advance(20)
            c.observe(x,world.truth[x])
    c.advance(300)
    return c,world


def stats(c,w):
    p = c.probabilities(c.energy,1)
    total = sum(p.get(s,0.) for s in IDS)
    out = dict(energy=c.energy,sleep=c.rhythm.sleep_depth,wait=p[None])
    for sid,r in w.roles.items():
        out[r] = p.get(sid,0.)
        out[r+"_given_contact"] = p.get(sid,0.)/total if total else 0.
    for label,keys in (("known",range(4)),("all",range(N))):
        out[label] = mean(row.index(max(row))==w.truth[x] and max(row)>1/K
                          for x in keys for row in [c.memory[x]])
        out[label+"_error"] = mean(1-c.memory[x][w.truth[x]] for x in keys)
    return out


def vector(c):
    return [v for row in c.memory for v in row]


def contacts(c,w):
    # Keep the same random stream and source positions in each counterfactual.
    c,w = deepcopy((c,w))
    counts = dict.fromkeys((*SOURCES,"wait"),0)
    for _ in range(40):
        c.advance(10)
        sid,token = c.initiate()
        counts[w.roles.get(sid,"wait")] += 1
        if sid:
            c.receive(sid,token,*w.next(sid))
    return counts


def load(c,w,seed,noisy,free=False):
    c = deepcopy(c)
    if free:
        c.cost = replace(c.cost,delta_w_scale=0.)
    rng = Random(seed+90000)
    initial = vector(c)
    path = 0.
    rows = []
    for t in range(40):
        x,y = rng.randrange(16),rng.randrange(K)
        c.advance(5)
        event = c.observe(x,y if noisy else w.truth[x])
        path += event["dw"]
        rows.append(dict(**event,**stats(c,w)))
    end = stats(c,w)
    end.update(coherence=dist(initial,vector(c))/(path+1e-12),path=path,
               burn=sum(r["burn"] for r in rows),error=mean(r["error"] for r in rows))
    immediate = contacts(c,w)
    c.advance(600)
    return dict(end=end,rest=stats(c,w),curve=rows,immediate=immediate,recovered=contacts(c,w))


def run(seed,mode,steps):
    c,w = start(seed,mode)
    events = {r:[] for r in SOURCES}
    bands = {k:dict.fromkeys((*SOURCES,"wait"),0) for k in ("low","high")}
    for t in range(steps):
        c.advance(10)
        band = bands["low" if c.energy<.5 else "high"]
        sid,token = c.initiate()
        if sid is None:
            band["wait"] += 1
            continue
        r = w.roles[sid]
        band[r] += 1
        events[r].append(c.receive(sid,token,*w.next(sid)))
    per = {r:dict(n=len(group),**{k:sum(e[k] for e in group)
            for k in ("dw","burn","progress","error")}) for r,group in events.items()}
    return dict(seed=seed,bands=bands,sources=per,before=stats(c,w),
                noise=load(c,w,seed,True),stable=load(c,w,seed,False),
                unpriced=load(c,w,seed,True,free=True))


def average(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}


def summarize(runs):
    out = dict(before=average([r["before"] for r in runs]),sources={},bands={})
    for source in SOURCES:
        rows = [r["sources"][source] for r in runs]
        n = sum(r["n"] for r in rows)
        out["sources"][source] = dict(n=n,**{k:sum(r[k] for r in rows)/n if n else None
                                         for k in ("dw","burn","error","progress")})
    for band in ("low","high"):
        out["bands"][band] = {k:sum(r["bands"][band][k] for r in runs) for k in (*SOURCES,"wait")}
    for kind in ("noise","stable","unpriced"):
        out[kind] = {key:average([r[kind][key] for r in runs]) for key in ("end","rest")}
        for period in ("immediate","recovered"):
            out[kind][period] = {k:sum(r[kind][period][k] for r in runs) for k in (*SOURCES,"wait")}
        out[kind]["curve"] = [average(batch) for batch in zip(*(r[kind]["curve"] for r in runs))]
    return out


def evaluate(seeds=range(20),steps=600):
    seeds = list(seeds)
    if not seeds or steps<1:
        raise ValueError("expected nonempty seeds and positive steps")
    runs,summary = {},{}
    for m in MODES:
        runs[m] = [run(seed,m,steps) for seed in seeds]
        summary[m] = summarize(runs[m])
        for row in runs[m]:
            for k in ("noise","stable","unpriced"):
                del row[k]["curve"]
    return dict(version=91,steps=steps,summary=summary,runs=runs)


if __name__=="__main__":
    Path("mara_v91.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

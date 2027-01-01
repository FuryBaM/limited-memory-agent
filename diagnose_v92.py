"""Paired V91 episodes. Scoring labels are outside the sleep loop."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from random import Random
import json

from diagnose_v91 import IDS, World, stats, average, K
from mara.replay92 import Replay

ARMS = ("off","replay","shift")
LOADS = ("stable","noise","unpriced","change")
POINTS = (0,10,30,60,120)


def start(seed=42,route="replay",consolidate=True):
    w = World(seed)
    c = Replay(IDS,seed+3000,route=route,consolidate=consolidate)
    for _ in range(8):
        for x in range(4):
            c.advance(20)
            c.observe(x,w.truth[x])
    c.advance(300)
    return c,w


def train(seed,steps,route="off",consolidate=True):
    c,w = start(seed,route,consolidate)
    for _ in range(steps):
        c.advance(10)
        sid,t = c.initiate()
        if sid:
            c.receive(sid,t,*w.next(sid))
    return c,w


def expose(c,w,seed,kind):
    rng = Random(seed+90000)
    original = c.cost
    if kind=="change":
        # Independent of the broken replay wiring, fixed across observations.
        remap = Random(seed+200000)
        w.truth[:16] = [(v+remap.randrange(1,K))%K for v in w.truth[:16]]
    if kind=="unpriced":
        c.cost = replace(original,delta_w_scale=0.)
    for _ in range(40):
        x,y = rng.randrange(16),rng.randrange(K)
        if kind in ("change","stable"):
            y = w.truth[x]
        c.advance(5)
        c.observe(x,y)
    c.cost = original


def correct(c,w):
    return [row.index(max(row))==w.truth[i] and max(row)>1/K
            for i,row in enumerate(c.memory)]


def rest(c,w,arm):
    c = deepcopy(c)
    c.route = arm
    initial = correct(c,w)
    depth0 = c.depth_seconds
    c.replay_cost = c.replay_path = 0.
    rows = []
    previous = 0
    for t in POINTS:
        c.advance(10*(t-previous))
        previous = t
        after = correct(c,w)
        scores = stats(c,w)
        rows.append(dict(t=t,energy=c.energy,depth=c.depth_seconds-depth0,
                         burn=c.replay_cost,path=c.replay_path,
                         repaired=sum(not a and b for a,b in zip(initial,after)),
                         lost=sum(a and not b for a,b in zip(initial,after)),
                         **{k:scores[k] for k in ("known","known_error","all","all_error")}))
    return rows


def evaluate(seeds=range(20),steps=600):
    seeds = list(seeds)
    if not seeds or steps<0:
        raise ValueError("expected seeds and nonnegative steps")
    runs = []
    for seed in seeds:
        c,w = train(seed,steps)
        row = dict(seed=seed,before=stats(c,w))
        for kind in LOADS:
            a,b = deepcopy((c,w))
            expose(a,b,seed,kind)
            row[kind] = {arm:rest(a,b,arm) for arm in ARMS}
        # Also measure full-time replay and isolate pending-to-stable transfer.
        for name,route,transfer in (("continuous","replay",True),("no_transfer","off",False)):
            a,b = train(seed,steps,route,transfer)
            expose(a,b,seed,"noise")
            row[name] = {arm:rest(a,b,arm) for arm in ("off","replay")}
        runs.append(row)
    summary = {kind:{arm:[average(batch) for batch in zip(*(r[kind][arm] for r in runs))]
                     for arm in runs[0][kind]}
               for kind in (*LOADS,"continuous","no_transfer")}
    return dict(version=92,steps=steps,summary=summary,runs=runs)


if __name__=="__main__":
    Path("mara_v92.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

"""Paired V92/V93 comparison on externally generated observations only."""
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from diagnose_v92 import IDS, World, average, expose, correct, POINTS
from mara.replay93 import AdaptiveReplay, MODES

CASES = ("stable","noise","unpriced","change","return")


def train(seed,steps,route="off",mode="redirect"):
    w = World(seed)
    c = AdaptiveReplay(IDS,seed+3000,route=route,mode=mode)
    for _ in range(8):
        for x in range(4):
            c.advance(20)
            c.observe(x,w.truth[x])
    c.advance(300)
    for _ in range(steps):
        c.advance(10)
        sid,t = c.initiate()
        if sid:
            c.receive(sid,t,*w.next(sid))
    return c,w


def score(c,w):
    good = correct(c,w)
    return dict(known=sum(good[:4])/4,affected=sum(good[:16])/16,
                all=sum(good)/len(good),error=sum(1-c.memory[i][w.truth[i]]
                                                for i in range(16))/16,
                energy=c.energy)


def rest(c,w):
    points = []
    start = c.replay_cost
    prev = 0
    for t in POINTS:
        c.advance((t-prev)*10)
        points.append(dict(t=t,burn=c.replay_cost-start,**score(c,w)))
        prev = t
    return points


def restore_world(c,old,seed):
    # New ordering of cues, original mapping. No resets or policy switches.
    rng = Random(seed+310000)
    for _ in range(40):
        x = rng.randrange(16)
        c.advance(5)
        c.observe(x,old.truth[x])


def paired(seed,steps):
    core,world = train(seed,steps)
    slow,_ = train(seed,steps,mode="slow")
    result = {case:{} for case in CASES}
    for case in CASES[:-1]:
        initial,w = deepcopy((core,world))
        expose(initial,w,seed,case)
        other,w2 = deepcopy((slow,world))
        expose(other,w2,seed,case)
        for mode in MODES:
            c = deepcopy(other if mode=="slow" else initial)
            c.route,c.mode = "replay",mode
            result[case][mode] = rest(c,w)
            if case=="change":
                restore_world(c,world,seed)
                result["return"][mode] = rest(c,world)
    return result


def continuous(seed):
    # All arms hear exactly the same balanced stream. Projection always active.
    base = World(seed)
    changed = deepcopy(base)
    rng = Random(410000+seed)
    changed.truth[:16] = [(v+rng.randrange(1,8))%8 for v in base.truth[:16]]
    agents = {m:AdaptiveReplay(IDS,3000+seed,mode=m) for m in MODES}
    rows = {m:[] for m in MODES}
    for world in (base,changed,base):
        for _ in range(8):
            order = list(range(16))
            rng.shuffle(order)
            for i in order:
                for c in agents.values():
                    c.advance(10)
                    c.observe(i,world.truth[i])
            for m,c in agents.items():
                rows[m].append(score(c,world))
        for m,c in agents.items():
            c.advance(600)
            rows[m].append(score(c,world))
    return rows


def evaluate(seeds=range(20),steps=600):
    seeds = list(seeds)
    if not seeds or steps<0:
        raise ValueError("expected seeds and nonnegative steps")
    runs = [dict(seed=s,**paired(s,steps),continuous=continuous(s)) for s in seeds]
    summary = {case:{m:[average(batch) for batch in zip(*(r[case][m] for r in runs))]
                     for m in MODES} for case in (*CASES,"continuous")}
    return dict(version=93,steps=steps,runs=runs,summary=summary)


if __name__=="__main__":
    Path("mara_v93.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

"""Paired closed-loop, yoked and common-exposure trials in synthetic worlds."""
import json
from collections import Counter
from math import log
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from diagnose_v74 import (MetabolicConfig, NAMES, select, available, status,
                          probe, separation, disagreement, grouping, persistence)
from mara.chunks57 import unit
from mara.dialogue75 import Core75

ARMS = ("active","yoked","common")
STEPS = 96
CHECKS = (0,24,48,72,96)
WARMUP = 96


def fresh(seed=42,precision="int4_sr",**kw):
    return Core75(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def world(seed):
    rng = Random(75000+seed)
    centers = [unit(rng.gauss(0,1) for _ in range(32)) for _ in range(8)]
    def sample(i,spread=.065):
        return unit(x+rng.gauss(0,spread) for x in centers[i])
    def offers():
        return {i:sample(i,.09) for i in rng.sample(range(8),3)}
    warmup = [sample(i%8) for i in range(WARMUP)]
    probes = [(i,sample(i)) for _ in range(6) for i in range(8)]
    audit = [offers() for _ in range(48)]
    rates = [(rng.uniform(.15,.85),rng.uniform(.05,.6)) for _ in centers]
    frames = []
    for _ in range(STEPS):
        menu = offers()
        outcomes = {i:(sample(i),float(rng.random()<rates[i][0]),float(rng.random()<rates[i][1]))
                    for i in menu}
        frames.append((menu,outcomes))
    return warmup,probes,audit,frames


def fork(path,seed,warmup,index,live):
    c = fresh(seed,mode="off",regulation="fixed",initiation=0.)
    c.hear("старт")
    c.set_rank("live" if live else "seeded",0 if live else index+1)
    bank = c.bank("A")
    for x in warmup:
        bank.respond(x,True)
    c.set_rank("off")
    bank.stochastic = c.stochastic = False
    c.regulator.mode = "adaptive"
    c.save(path)
    return c.rank.hardware,c.rank.fallback


def run(path,data,replay=None):
    _,probes,audit,frames = data
    c = Core75.load(path,backend="py")
    b = c.bank("A")
    proposals,seen,values,checks = [],[],[],[]
    def measure():
        codes = probe(b,probes)
        checks.append(dict(choices=[c.prefer(menu) for menu in audit],codes=codes,
                           separation=separation(probes,codes)))
    measure()
    for t,(menu,outcomes) in enumerate(frames):
        proposed = c.prefer(menu)
        actual = proposed if replay is None else replay[t]
        c.experience_source(actual,*outcomes[actual])
        proposals.append(proposed)
        seen.append(actual)
        _,good,bad = outcomes[actual]
        values.append(good-1.25*bad)
        if t+1 in CHECKS:
            measure()
    # One common follow-up without fresh noise or self-selection.
    c.advance(60.)
    for x in data[0]:
        b.respond(x,True)
    measure()
    return dict(checks=checks,proposals=proposals,seen=seen,value=mean(values),
                peak=c.memory.peak,weights=c.regulator.weights)


def entropy(seq):
    return -sum(n/len(seq)*log(n/len(seq),8) for n in Counter(seq).values())


def summarize(rows):
    points = list(zip(*(r["checks"] for r in rows)))
    stable = persistence([x["choices"] for x in points[-2]],
                         [x["choices"] for x in points[-1]])
    return dict(own=stable["own"],other=stable["other"],preference=[disagreement([x["choices"] for x in p]) for p in points],
                grouping=[disagreement([grouping(x["codes"]) for x in p]) for p in points],
                separation=[mean(x["separation"] for x in p) for p in points],
                exposure=disagreement([r["seen"] for r in rows]),
                entropy=mean(entropy(r["seen"]) for r in rows),
                match=mean(a==b for r in rows for a,b in zip(r["proposals"],r["seen"])),
                value=mean(r["value"] for r in rows),peak=max(r["peak"] for r in rows))


def experiment(seed,n,live):
    data = world(seed)
    common = [next(iter(menu)) for menu,_ in data[3]]
    with TemporaryDirectory() as td:
        paths = [Path(td)/f"{i}.json" for i in range(n)]
        counts = [fork(p,seed,data[0],i,live) for i,p in enumerate(paths)]
        active = [run(p,data) for p in paths]
        # Cyclic assignment preserves the entire collection of experiences.
        yoked = [run(p,data,active[(i+1)%n]["seen"]) for i,p in enumerate(paths)]
        shared = [run(p,data,common) for p in paths]
        if run(paths[0],data,active[0]["seen"])!=active[0]:
            raise AssertionError("self-replay mismatch")
    for a,y,s in zip(active,yoked,shared):
        if not a["checks"][0]==y["checks"][0]==s["checks"][0]:
            raise AssertionError("fork mismatch")
    groups = {k:summarize(rows) for k,rows in zip(ARMS,(active,yoked,shared))}
    return dict(seed=seed,groups=groups,hardware=sum(x for x,_ in counts),
                fallback=sum(x for _,x in counts),routes=[r["seen"] for r in active])


def evaluate(n=20,seeds=range(5),live=True):
    seeds = list(seeds)
    if type(n)!=int or n<2 or len(seeds)<2 or len(set(seeds))!=len(seeds):
        raise ValueError("need at least two replicas and two distinct worlds")
    runs = []
    for seed in seeds:
        runs.append(experiment(seed,n,live))
        print(len(runs),"/",len(seeds),flush=True)
    groups = {}
    for arm in ARMS:
        rows = [r["groups"][arm] for r in runs]
        groups[arm] = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            if isinstance(values[0],list):
                groups[arm][key] = [mean(col) for col in zip(*values)]
            else:
                groups[arm][key] = max(values) if key=="peak" else mean(values)
    effects = {}
    for control in ARMS[1:]:
        for metric in ("preference","grouping","separation"):
            for i,stage in ((-2,"end"),(-1,"followup")):
                delta = [r["groups"]["active"][metric][i]-r["groups"][control][metric][i] for r in runs]
                effects[f"{control}_{metric}_{stage}"] = dict(delta=delta,mean=mean(delta),
                    se=stdev(delta)/len(runs)**.5)
    return dict(version=75,n=n,live=live,selected=NAMES[select("auto")],worlds=runs,
                groups=groups,effects=effects,checks=[*CHECKS,"common"],warmup=WARMUP)


if __name__=="__main__":
    Path("mara_v75.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

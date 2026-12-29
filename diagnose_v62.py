"""V62. Paired probes of learned transitions, two-hop recall and interference."""
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter_ns

from diagnose_v61 import (NAMES, select, available, status, rest_speed, HypothesisField,
                          fresh as previous, MetabolicConfig)
from mara.dialogue62 import Chunks62, Core62

CHAINS = [("река","лодка","весло"),("поезд","вагон","билет"),
          ("книга","страница","буква"),("гитара","струна","звук")]
NEW = ["реки","поезда","книги","гитары"]
MODES = ("on","off","shuffled")


def fresh(seed=42,precision="int4_sr",**kw):
    return Core62(seed=seed,precision=precision,backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def trial(seed,groups,variants,continuous=False,bank_type=Chunks62,after_training=None):
    b = bank_type(seed)
    rng = Random(seed)
    # In the stream control, track incidental pairs across boundaries too.
    last = None
    pairs = [(g[i],g[i+1]) for g in groups for i in (0,1)]
    seen = set()
    for _ in range(12):
        for a,z in rng.sample(pairs,len(pairs)):
            if not continuous:
                b.reset()
            src = b.respond(a,True)[0]
            dest = b.respond(z,True)[0]
            if continuous and last is not None:
                seen.add((last,src))
            last = dest
            seen.add((src,dest))
    b.reset()
    if after_training is not None:
        after_training(b)
    # Freeze the trained prototypes. Random relabelling preserves edge signs,
    # topology and degree distribution, including the diagonal of zeros.
    order = rng.sample(range(8),8)
    shift = rng.randrange(1,8)
    perm = dict(zip(order,order[shift:]+order[:shift]))
    def index(x):
        return b.respond(x,isolated=True)[0]
    def read(cue,hops,mode):
        if mode=="off":
            return (0.,)*8
        if mode=="on":
            return b.probe(cue,hops)
        values = b.probe(perm[cue],hops)
        return tuple(values[perm[i]] for i in range(8))
    result = {}
    for name,hops,inputs in (("direct",1,[g[0] for g in groups]),
                             ("chain",2,[g[0] for g in groups]),
                             ("variant",1,variants)):
        targets = [index(g[hops]) for g in groups]
        result[name] = {}
        for mode in MODES:
            hits, margins, ties = [],[],[]
            for i,x in enumerate(inputs):
                values = read(index(x),hops,mode)
                for j,target in enumerate(targets):
                    if i!=j:
                        delta = values[targets[i]]-values[target]
                        margins.append(delta)
                        hits.append((delta>0)+.5*(delta==0))
                        ties.append(delta==0)
            result[name][mode] = dict(hit=mean(hits),margin=mean(margins),ties=mean(ties))
    # Look for composition without a direct shortcut in the learned bank.
    strict = {m:[] for m in MODES}
    matrix = b.links.matrix()
    for i,g in enumerate(groups):
        src,mid,dest = map(index,g)
        if len({src,mid,dest})<3 or (src,dest) in seen or matrix[src][dest]:
            continue
        for j,other in enumerate(groups):
            alt = index(other[-1])
            if i==j or alt in (src,mid,dest) or (src,alt) in seen or matrix[src][alt]:
                continue
            for mode in MODES:
                values = read(src,2,mode)
                delta = values[dest]-values[alt]
                strict[mode].append((delta>0)+.5*(delta==0))
    result["strict"] = strict
    weights = [x for row in b.links.matrix() for x in row]
    return dict(seed=seed,positive=sum(x>0 for x in weights),negative=sum(x<0 for x in weights),
                used=len({index(x) for g in groups for x in g}),**result)


def probes(seeds,continuous=False):
    encode = HypothesisField(previous(),"A","").encode
    groups = [[encode(word) for word in g] for g in CHAINS]
    variants = [encode(x) for x in NEW]
    trials = [trial(s,groups,variants,continuous) for s in seeds]
    avg = {task:{m:{k:mean(t[task][m][k] for t in trials)
                    for k in ("hit","margin","ties")} for m in MODES}
           for task in ("direct","chain","variant")}
    strict = {m:[v for t in trials for v in t["strict"][m]] for m in MODES}
    return dict(avg=avg,trials=trials,strict_n=len(strict["on"]),
                strict={m:mean(v) if v else None for m,v in strict.items()},mean_blocks=mean(t["used"] for t in trials))


def reversal(seed):
    # Inject known winners only for this mechanistic test, bypassing language.
    b = Chunks62(seed)
    rows = []
    for target in [1]*10+[2]*10+[1]*10:
        b.reset()
        b.observe(0)
        b.observe(target)
        rows.append(b.links.matrix()[0][1:3])
    return rows


def wave():
    b = Chunks62(42)
    for _ in range(10):
        for i in range(3):
            b.reset()
            b.observe(i)
            b.observe(i+1)
    b.reset()
    b.observe(0)
    matrix = b.links.matrix()
    history = [list(b.links.activity)]
    seen = set()
    for _ in range(12):
        b.decay(1)
        history.append(list(b.links.activity))
    b.decay(12000)
    return dict(matrix=matrix,activity=history,after_rest=b.links.matrix())


def dialogue():
    costs = {"V61":[], "V62":[]}
    changes = []
    for seed in range(4):
        models = {"V61":previous(seed), "V62":fresh(seed)}
        for i,x in enumerate([w for g in CHAINS for w in g]*3):
            outputs = []
            for m in (("V61","V62") if i%2 else ("V62","V61")):
                c = models[m]
                start = perf_counter_ns()
                outputs.append(c.hear(x).text)
                costs[m].append((perf_counter_ns()-start)/1e6)
                c.advance(.1)
            if outputs[0]!=outputs[1]:
                changes.append(dict(seed=seed,turn=i+1,cue=x,**dict(zip(
                    ("V61","V62") if i%2 else ("V62","V61"),outputs))))
    return dict(hear_ms={k:median(v) for k,v in costs.items()},
                different=len(changes),changes=changes,turns=len(costs["V62"]))


def evaluate(n=100000,repeats=7,seeds=range(40)):
    seeds = list(seeds)
    print("Покой",n,flush=True)
    timing = rest_speed(n,repeats,Chunks62(42),"V62")
    print("Связи",len(seeds),"сидов",flush=True)
    result = probes(seeds)
    reversal_rows = [reversal(s) for s in seeds]
    curve = [[mean(t[i][j] for t in reversal_rows) for j in range(2)] for i in range(30)]
    print("Диалог",flush=True)
    return dict(version=62,selected=NAMES[select("auto")],timing=timing,
                chains=CHAINS,variants=NEW,probes=result,stream=probes(seeds,True),reversal=curve,
                wave=wave(),costs=dialogue())


if __name__=="__main__":
    Path("mara_v62.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),encoding="utf8")

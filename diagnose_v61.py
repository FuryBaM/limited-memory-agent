"""Paired V60-B excitability ablation. Class labels are used only for scoring."""
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter_ns

from diagnose_v60 import (PHRASES, NAMES, available, select, status, language,
                          synthetic, rest_speed, baseline, HypothesisField, unit)
from mara.dialogue61 import Chunks61, Core61, REGIMES
from mara.metabolism import MetabolicConfig

EXTRA = [
    ("мотор работает","запуск мотора","заглушить мотор","мотор заглох","двигатель перегрелся"),
    ("играть на гитаре","струны гитары","настроить гитару","гитара звучит","аккорд на ладах"),
    ("яблони цветут","посадить яблоню","ветка яблони","яблоня растёт","фрукты в саду"),
    ("шить платье","выкройка платья","надеть платье","платье готово","ткань и нитки"),
    ("лететь на самолёте","самолёт взлетел","крыло самолёта","самолёт садится","пилот в кабине"),
    ("включить лампу","свет лампы","поставить лампу","лампа погасла","выключатель у двери"),
]


def fresh(seed=42, precision="int4_sr", **kw):
    return Core61(seed=seed, precision=precision, backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045), **kw)


def bank(mode,seed,hold=None):
    return Chunks61(seed,regime=mode)


def summary(trials):
    avg = {k:{m:mean(t[k][m] for t in trials) for m in trials[0][k]}
           for k in trials[0] if k!="seed"}
    paired = {}
    for side in ("left","right"):
        deltas = [t[side]["novel"]-t["shuffled_"+side]["novel"] for t in trials]
        paired[side] = dict(delta=mean(deltas), wins=sum(x>0 for x in deltas),
                            ties=deltas.count(0), losses=sum(x<0 for x in deltas))
    return dict(avg=avg, paired=paired)


def probe(seeds, phrases=PHRASES):
    encode = HypothesisField(baseline(),"A","").encode
    groups = [[encode(x) for x in g] for g in phrases]
    results = {}
    for mode in REGIMES:
        trials = [dict(seed=s, synthetic=synthetic(mode,s,None,bank),
                       **language(mode,s,None,groups,bank)) for s in seeds]
        results[mode] = dict(trials=trials, **summary(trials))
    return results


def dynamics(mode):
    b = bank(mode,42)
    points = []
    for t in range(24):
        if t<12:
            winner,_ = b.respond([1.]*32,True)
        else:
            winner = None
            b.decay(1)
        points.append(dict(t=t+1,winner=winner,**{k:v for k,v in b.state().items()
                                                 if k in ("fatigue","facilitation","cooldown")}))
    return points


def costs():
    rng = Random(601)
    vectors = [unit(rng.gauss(0,1) for _ in range(32)) for _ in range(256)]
    times = {m:[] for m in REGIMES}
    for i in range(12):
        j = i%4
        for mode in REGIMES[j:]+REGIMES[:j]:
            b = bank(mode,57)
            start = perf_counter_ns()
            for x in vectors:
                b.respond(x,True)
            times[mode].append((perf_counter_ns()-start)/1000/len(vectors))
    hear = {m:[] for m in REGIMES}
    different = dict.fromkeys(REGIMES,0)
    phrases = [p for group in PHRASES for p in group[:3]]
    for seed in range(4):
        models = {m:fresh(seed,regime=m) for m in REGIMES}
        for i,x in enumerate(phrases*2):
            outs = {}
            j = i%4
            for m in REGIMES[j:]+REGIMES[:j]:
                c = models[m]
                start = perf_counter_ns()
                outs[m] = c.hear(x).text
                hear[m].append((perf_counter_ns()-start)/1e6)
                c.advance(.1)
            for m in REGIMES:
                different[m] += outs[m]!=outs["fixed"]
    return dict(input_us={k:median(v) for k,v in times.items()},
                hear_ms={k:median(v) for k,v in hear.items()},
                different_from_fixed=different,turns=len(hear["fixed"]))


def evaluate(n=100000,repeats=7):
    print("Покой",n,flush=True)
    timing = rest_speed(n,repeats,bank("both",42),"both")
    print("Перенос",flush=True)
    original = probe(range(40))
    for row in original.values():
        row["v60_seeds"] = summary(row["trials"][:10])
        row["new_seeds"] = summary(row["trials"][10:])
    extra = probe(range(40), EXTRA)
    holdout = probe(range(40,80), EXTRA)
    print("Диалог",flush=True)
    return dict(version=61,selected=NAMES[select("auto")], timing=timing, costs=costs(),
                phrases=PHRASES, extra_phrases=EXTRA, probes=original, extra=extra, holdout=holdout,
                dynamics={m:dynamics(m) for m in REGIMES})


if __name__=="__main__":
    report=evaluate()
    Path("mara_v61.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")

"""Paired consolidation and interference trials from identical trained banks."""
import ctypes as C
import json
from pathlib import Path
from statistics import mean

from diagnose_v62 import (NAMES,select,available,status,rest_speed,HypothesisField,
                          MetabolicConfig,CHAINS,NEW,trial)
from mara.dialogue62 import Chunks62
from mara.dialogue63 import Chunks63,Core63,Q,native63

ARMS = ("V62","awake","sleep")
POINTS = (0,300,600,900,1200,1800,2400,3600,6000,9000,12000)


def fresh(seed=42,precision="int4_sr",**kw):
    return Core63(seed=seed,precision=precision,backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def rhythm(ticks):
    # Replay one unforced, silent V48 rhythm to all banks, without phase labels.
    c = fresh()
    energy = c.energy
    depths = (C.c_float*ticks)()
    for i in range(ticks):
        energy = c.chemistry.step(energy)
        depths[i] = c.chemistry.sleep_depth
    return depths


def rest(b,arm,depths):
    n = len(depths)
    if arm=="V62":
        Chunks62.decay(b,n)
    elif arm=="awake":
        b.decay(n)
    elif arm=="sleep":
        b.decay(n,depths)
    else:
        raise ValueError(arm)


def teach(b,src,dest):
    b.reset()
    b.observe(src)
    b.observe(dest)


def retention(seed,reps,arm,segments):
    b = Chunks63(seed)
    for _ in range(reps):
        teach(b,0,1)
        teach(b,1,2)
    b.reset()
    rows = []
    for segment in [None,*segments]:
        if segment is not None:
            rest(b,arm,segment)
        w = b.links.matrix()[0][1]
        rows.append(dict(weight=w,alive=int(w>0),chain=b.probe(0,2)[2],
                         stable=b.evidence.stable[1]/Q if arm!="V62" else 0,
                         pending=b.evidence.pending[1]/Q if arm!="V62" else 0))
    return rows


def reversal(seed,depths):
    b = Chunks63(seed)
    for _ in range(12):
        teach(b,0,1)
    b.decay(len(depths),depths)
    rows = []
    for target in [None]+[2]*10+[1]*10:
        if target is not None:
            teach(b,0,target)
        rows.append(dict(old=b.links.matrix()[0][1],new=b.links.matrix()[0][2],
                         stable_old=b.evidence.stable[1]/Q,stable_new=b.evidence.stable[2]/Q))
    return rows


def curve(runs):
    return [{k:mean(r[k] for r in step) for k in step[0]} for step in zip(*runs)]


def language(seeds,depths):
    encode = HypothesisField(fresh(),"A","").encode
    groups = [[encode(x) for x in g] for g in CHAINS]
    variants = [encode(x) for x in NEW]
    result = {}
    for arm in ("before",*ARMS):
        def after(b):
            if arm!="before":
                rest(b,arm,depths)
        rows = [trial(s,groups,variants,False,Chunks63,after) for s in seeds]
        avg = {task:{m:mean(r[task][m]["hit"] for r in rows)
                     for m in ("on","shuffled","off")} for task in ("direct","chain","variant")}
        result[arm] = dict(avg=avg,trials=rows)
    return result


def evaluate(n=100000,repeats=7,seeds=range(40)):
    seeds = list(seeds)
    depths = rhythm(POINTS[-1])
    print("Покой",n,flush=True)
    timing = rest_speed(n,repeats,Chunks63(42),"V63",native63().mara_rest63)
    segments = [(C.c_float*(z-a))(*depths[a:z]) for a,z in zip(POINTS,POINTS[1:])]
    short = (C.c_float*1200)(*depths[:1200])
    print("Устойчивость",len(seeds),"сидов",flush=True)
    retention_data = {}
    for reps in (1,3,12):
        cases = {}
        for arm in ARMS:
            runs = [retention(s,reps,arm,segments) for s in seeds]
            cases[arm] = dict(avg=curve(runs),trials=runs)
        retention_data[str(reps)] = cases
    change = [reversal(s,short) for s in seeds]
    print("Проверка на словах",flush=True)
    return dict(version=63,selected=NAMES[select("auto")],timing=timing,seeds=seeds,
                ticks=POINTS,depth_per_second=list(depths[9::10]),retention=retention_data,
                reversal=dict(avg=curve(change),trials=change),language=language(seeds,depths))


if __name__=="__main__":
    Path("mara_v63.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),encoding="utf8")

"""Paired noise sweep. Labels and scoring stay outside the online learner."""
import ctypes as C
import json
from collections import Counter
from math import log2
from pathlib import Path
from statistics import mean

from diagnose_v63 import (select,available,NAMES,status,MetabolicConfig,CHAINS,NEW,trial,
                          HypothesisField,rest_speed,fresh as previous)
from mara.dialogue64 import Chunks64,Core64,MODES,entropy_words,native64

LEVELS = (.003,.01,.03,.1,.3)


def fresh(seed=42,precision="int4_sr",**kw):
    return Core64(seed=seed,precision=precision,backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def physiology(n):
    c = previous()
    energy,s = c.energy,c.chemistry
    depths,gains = (C.c_float*n)(),(C.c_float*n)()
    for i in range(n):
        energy = s.step(energy)
        depths[i] = s.sleep_depth
        gains[i] = energy*(.35+.65*s.sleep_depth)/(1+s.adenosine+s.cortisol)
    return depths,gains


def trained(seed,groups,variants):
    saved = []
    trial(seed,groups,variants,bank_type=Chunks64,after_training=saved.append)
    return saved[0]


def comparisons(b,ids,hops):
    # Same blend as dialogue. Two hops are prescribed only by this probe.
    targets = [g[hops] for g in ids]
    out = []
    for i,g in enumerate(ids):
        drive = b.probe(g[0],hops)
        scores = [.7*drive[t]+.3*b.links.activity[t] for t in targets]
        for j,v in enumerate(scores):
            if i!=j:
                out.append(int(scores[i]>v)-int(scores[i]<v))
    return out


def weak_probe(bank,ids,depths,gains,tape):
    # Same two ticks on each copy. Only the cue differs from the sham arm.
    def branch(cue):
        b = Chunks64(mode=bank.mode,amplitude=bank.amplitude)
        b.links.restore(bank.links.state())
        b.evidence.restore(bank.evidence.state(),b.links)
        b.noise.rng,b.noise.phase = bank.noise.rng,bank.noise.phase
        if cue is not None:
            b.links.activity[cue] = min(1.,b.links.activity[cue]+.1)
        b.decay(2,depths,gains=gains,tape=tape)
        return list(b.links.activity)
    sham = branch(None)
    outcomes = []
    for i,(cue,_,dest) in enumerate(ids):
        pulse = branch(cue)
        delta = [p-s for p,s in zip(pulse,sham)]
        for j,(_,_,other) in enumerate(ids):
            if i!=j:
                outcomes.append(int(delta[dest]>delta[other])-int(delta[dest]<delta[other]))
    return outcomes


def score(out,base):
    pairs = list(zip(out,base))
    return dict(hit=.5+.5*mean(out),wins=out.count(1),losses=out.count(-1),ties=out.count(0),
                rescued=pairs.count((1,0)),false=pairs.count((-1,0)),
                spoiled=pairs.count((-1,1)),corrected=pairs.count((1,-1)))


def spontaneous(trace,matrix):
    # Late quiet window. No visual threshold is fed back into the model.
    frames = [trace[i:i+8] for i in range(0,len(trace),8)]
    peak = [max(range(8),key=x.__getitem__) if max(x)>0 else -1 for x in frames]
    counts = Counter(i for i in peak if i>=0)
    probs = [n/sum(counts.values()) for n in counts.values()]
    pairs = [(i,j) for i,j in zip(peak,peak[1:]) if min(i,j)>=0]
    n = max(1,len(pairs))
    return dict(diversity=-sum(p*log2(p) for p in probs),
                mean_square=mean(v*v for v in trace),
                repeats=sum(i==j for i,j in pairs)/n,
                cycles=sum(i==k and i!=j and min(i,j)>=0
                           for i,j,k in zip(peak,peak[1:],peak[2:]))/max(1,len(peak)-2),
                aligned=sum(matrix[i][j]>0 for i,j in pairs)/n,
                reversed=sum(matrix[j][i]>0 for i,j in pairs)/n)


def run(seed,groups,variants,depths,gains,levels,record=None):
    source = trained(seed,groups,variants)
    ids = [[source.respond(x,isolated=True)[0] for x in g] for g in groups]
    n = len(depths)
    if record is None:
        tape,hw = entropy_words(source.word_count(n))
        record = dict(hex=tape.hex(),rdseed=hw,system=len(tape)//8-hw)
    else:
        tape = bytes.fromhex(record["hex"])
    prefix = [(C.c_float*(n-2))(*v[:-2]) for v in (depths,gains)]
    suffix = [(C.c_float*2)(*v[-2:]) for v in (depths,gains)]
    results = {}
    reference = None
    for mode in MODES:
        for amp in ((0.,) if mode=="off" else levels):
            b = Chunks64(seed,mode=mode,amplitude=amp)
            b.restore(source.state())
            b.links.restore(source.links.state())
            b.evidence.restore(source.evidence.state(),b.links)
            cut = 8*b.word_count(n-2)
            raw = tape if mode=="entropy" else b""
            trace = b.decay(n-2,prefix[0],gains=prefix[1],tape=raw[:cut],capture=True)
            weak = weak_probe(b,ids,*suffix,raw[cut:])
            tail = b.decay(2,suffix[0],gains=suffix[1],tape=raw[cut:],capture=True)
            fingerprint = (bytes(b.links.edges),b.links.rng,bytes(b.evidence),b.state())
            outcomes = [comparisons(b,ids,h) for h in (1,2)]
            if reference is None:
                reference,base,weak_base = fingerprint,outcomes,weak
            if reference!=fingerprint:
                raise RuntimeError("noise changed learning state")
            name = mode if mode=="off" else f"{mode}_{amp:g}"
            # Measure the last 256 steps, using the graph at the end of the window.
            stats = spontaneous(trace[-2032:]+list(tail),b.links.matrix())
            results[name] = dict(direct=score(outcomes[0],base[0]),chain=score(outcomes[1],base[1]),
                                 weak=score(weak,weak_base),activity=stats,tail=list(b.links.activity))
    return dict(seed=seed,entropy=record,rows=results)


def sweep(seeds,levels=LEVELS,ticks=12000,replay=None):
    seeds,levels = list(seeds),list(levels)
    if replay is not None:
        seeds,levels,ticks = replay["seeds"],replay["levels"],replay["ticks"]
    encode = HypothesisField(previous(),"A","").encode
    groups = [[encode(x) for x in g] for g in CHAINS]
    variants = [encode(x) for x in NEW]
    d,g = physiology(ticks)
    trials = [run(s,groups,variants,d,g,levels,None if replay is None else replay["trials"][i]["entropy"])
              for i,s in enumerate(seeds)]
    summary = {}
    for name in trials[0]["rows"]:
        rows = [t["rows"][name] for t in trials]
        summary[name] = {task:{k:(mean if k=="hit" or task=="activity" else sum)(
            r[task][k] for r in rows) for k in rows[0][task]} for task in ("direct","chain","weak","activity")}
    return dict(seeds=seeds,levels=levels,ticks=ticks,trials=trials,summary=summary,
                sources={k:sum(t["entropy"][k] for t in trials) for k in ("rdseed","system")})


def evaluate(n=100000,repeats=7,seeds=range(40)):
    print("Покой",n,flush=True)
    timing = rest_speed(n,repeats,Chunks64(42),"V64",native64().mara_rest64,True)
    print("Шум и перенос",flush=True)
    data = sweep(seeds)
    return dict(version=64,selected=NAMES[select("auto")],timing=timing,**data)


if __name__=="__main__":
    Path("mara_v64.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),encoding="utf8")

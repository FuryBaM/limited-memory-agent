"""Endogenous initiation and external competition with matched histories."""
import json
from pathlib import Path
from statistics import mean

from diagnose_v69 import MetabolicConfig, select, NAMES, available, status
from diagnose_v70 import reference
from mara.dialogue49 import Dynamics, transitions
from mara.dialogue71 import Core71
from mara.sequence import normalize

WORDS = ("вэм","зор","кув","тэн","мюл")
TICKS = 800
CASES = ("empty","off","no_replay","open_loop","closed","reverse","mixed_off","mixed")


def fresh(seed=42,precision="int4_sr",**kw):
    return Core71(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def evidence(c):
    return [(r.speaker,r.cue,r.value,r.strength,r.residual) for r in transitions(c.associative)]


def trial(seed,case):
    mixed = case in ("mixed_off","mixed")
    c = fresh(seed,mode="off",initiation=float(case not in ("off","mixed_off")),
              feedback_gain=0. if case=="open_loop" else .32,
              dynamics=Dynamics(replay=float(case!="no_replay")))
    if mixed:
        for s in range(8):
            c.choose(s,[0])
            c.settle((s+1)%8,(s+1)/8,(7-s)/8)
    words = WORDS[::-1] if case=="reverse" else WORDS
    if case!="empty":
        for w in words:
            c.hear(w)
    before = evidence(c)
    known = {(a,b) for a,b in zip(words,words[1:])}
    external,events,curve = [],[],[]
    for i in range(TICKS):
        if mixed and 590<=i<710 and i%6==0:
            key = c.signal(i%8,0,4,.8)
            if key is None:
                raise AssertionError("external signal dropped")
            external.append(c.jobs[key])
        c.advance(.1)
        e = c.event
        if e and e["tick"]==c.ticks:
            assert (e["cue"],normalize(e["value"])) in known
            events.append(e)
        if mixed and c.running in c.jobs and c.jobs[c.running].done:
            j = c.jobs[c.running]
            actual = c.resolve(j.number,1.,0.)
            assert max(abs(a-b) for a,b in zip(actual,reference(j.state,j.horizon)))<1e-10
        if i%10==9:
            curve.append(dict(depth=c.chemistry.sleep_depth,energy=c.energy,
                              active=sum(r.inner[1] for r in transitions(c.associative)),
                              started=c.started,completed=c.completed))
    assert evidence(c)==before
    assert c.started==c.completed+c.faded+len(c.cursors)
    metrics = dict(started=c.started,completed=c.completed,faded=c.faded,steps=len(events),
                   multi=sum(e["step"]>1 and e["done"] for e in events),
                   resumed=sum(e["done"] and e["resumes"]>0 for e in events),
                   injected=sum(e["injected"] for e in events),cost=c.internal_cost,
                   energy=c.energy,peak=c.memory.peak,
                   coverage=len({(e["cue"],e["value"]) for e in events})/len(known))
    if mixed:
        metrics.update(wait=mean((j.first or TICKS+1)-1-j.born for j in external),
                       latency=mean((j.last if j.done else TICKS)-j.born for j in external),
                       external_done=sum(j.done for j in external),external=len(external))
    return metrics,curve,events


def evaluate(seeds=range(40)):
    seeds = list(seeds)
    runs = {}
    for case in CASES:
        print(case,len(seeds),flush=True)
        rows,curves,events = zip(*(trial(s,case) for s in seeds))
        runs[case] = dict(avg={k:mean(r[k] for r in rows) for k in rows[0]},
                          trials=rows,peak=max(r["peak"] for r in rows),
                          curve=[{k:mean(v[k] for v in sample) for k in sample[0]}
                                 for sample in zip(*curves)],example=events[0])
    return dict(version=71,selected=NAMES[select("auto")],ticks=TICKS,seeds=seeds,
                words=WORDS,scenarios=runs)


if __name__=="__main__":
    Path("mara_v71.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

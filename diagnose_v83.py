"""Paired lexical transfer, interference and population overlap."""
import json
from pathlib import Path
from statistics import mean

from diagnose_v77 import UNKNOWN, EXAMPLES
from diagnose_v78 import chain
from diagnose_v81 import observe, summarize
from mara.dialogue82 import Core82
from mara.dialogue83 import Core83, COUNT, Assemblies


def fresh(seed=42, cls=Core83):
    return cls(seed=seed, backend="py", precision="int4_sr")


def jaccard(a,b):
    return len(a & b)/max(1,len(a | b))


def probes(c, questions):
    # Same frozen experience for every read. No calls to hear or motor training.
    a = c.areas
    old = a.state,a.source
    def read(text):
        a.state = {k:{} for k in "wmb"}
        a.excite(c.language,text,c.energy)
        return {(k,i) for k,row in a.state.items() for i in row}
    q,r = (x[0] for x in questions)
    try:
        first = read(q)
        same = read(q.replace("Что","Скажи что"))
        other = read(r.replace("Что","Скажи что"))
        frozen = first
        if isinstance(a,Assemblies):
            params = a.rows,a.load
            try:
                a.rows = bytearray(len(a.rows))
                a.load = [0.]*COUNT
                frozen = read(q)
            finally:
                a.rows,a.load = params
        return dict(active=len(first)/COUNT, same=jaccard(first,same),
                    different=jaccard(first,other), change=len(first ^ frozen))
    finally:
        a.state,a.source = old


def trial(cls,seed):
    lines, questions = chain(seed)
    distractors = [f"{n} любит {v}." for n,v in zip(UNKNOWN,EXAMPLES)]
    tests = []
    peak = 0
    # Independent histories. The delayed arm never hears the immediate probe.
    for q,answer in questions:
        for extra in ([],distractors):
            c = fresh(seed,cls)
            for text in lines+extra:
                c.hear(text)
                c.advance(5)
            stats = probes(c,questions if q==questions[0][0] else questions[::-1])
            first = observe(c,q)
            first.update(stats, total_cost=c.metabolism.last.total_cost)
            peak = max(peak,c.memory.peak)
            if extra:
                tests[-1]["late"] = first
            else:
                c.advance(5)
                tests.append(dict(first=first,repeat=observe(c,q),expected=answer))
                peak = max(peak,c.memory.peak)
    return dict(seed=seed,peak=peak,probes=tests)


def metrics(runs):
    result = summarize(runs)
    result["late"] = summarize([dict(peak=r["peak"],probes=[
        dict(p,first=p["late"]) for p in r["probes"]]) for r in runs])["first"]
    pairs = [p for r in runs for p in r["probes"]]
    correct = lambda p,k: p[k]["output"].strip(" .!?").casefold()==p["expected"]
    result["retained"] = sum(correct(p,"first") and correct(p,"late") for p in pairs)
    for stage in ("first","late"):
        for key in ("active","same","different","change","total_cost"):
            result[stage][key] = mean(p[stage][key] for p in pairs)
    return result


def evaluate(seeds=range(20)):
    groups = dict(v82=[],v83=[])
    for seed in seeds:
        for name,cls in (("v82",Core82),("v83",Core83)):
            groups[name].append(trial(cls,seed))
        print("V83",seed,flush=True)
    return dict(version=83, pause=5, groups=groups,
                summary={k:metrics(g) for k,g in groups.items()})


if __name__=="__main__":
    Path("mara_v83.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

"""Compare unmodified V83 and V85; intervene only on separate test copies."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnose_v77 import UNKNOWN, EXAMPLES
from diagnose_v78 import chain
from mara.dialogue83 import Core83
from mara.dialogue85 import Core85, Synapses
from mara.language77 import key, spans


def fresh(seed=42, cls=Core85):
    return cls(seed=seed,backend="py",precision="int4_sr")


def test_copy(cls,path,q,arm):
    c = cls.load(path,backend="py")
    if arm=="no_fast":
        c.language.traces.clear()
        c.language.contacts.clear()
    if arm=="no_weights":
        c.language.synapses = Synapses()
    fast = len(c.language.traces)
    prediction,score,_ = c.language.propagate(q,c.energy)
    turn = c.hear(q)
    return dict(prediction=prediction,score=score,output=turn.text,
                peak=c.memory.peak,fast=fast,cost=c.metabolism.last.total_cost)


def trial(cls,seed,broken=False):
    lines,questions = chain(seed,broken=broken)
    c = fresh(seed,cls)
    for text in lines:
        c.hear(text)
        c.advance(5)
    rows = [dict(question=q,expected=None if broken else answer,curve=[],arms={})
            for q,answer in questions]
    with TemporaryDirectory() as td:
        path = Path(td)/"probe.json"
        for i in range(len(UNKNOWN)+1):
            if i:
                c.hear(f"{UNKNOWN[i-1]} любит {EXAMPLES[i-1]}.")
                c.advance(5)
            for r in rows:
                q = r["question"]
                addr = key(" ".join(spans(q)[1:-1]))
                word,score,_ = c.language.propagate(q,c.energy)
                r["curve"].append(dict(fast=addr in c.language.traces,
                                       prediction=word,score=score))
            if i in (0,len(UNKNOWN)):
                c.save(path)
                arms = ["late" if i else "before"]
                if i and not broken and cls is Core85:
                    arms += ["no_fast","no_weights"]
                for r in rows:
                    for arm in arms:
                        r["arms"][arm] = test_copy(cls,path,r["question"],arm)
    return dict(seed=seed,peak=c.memory.peak,rows=rows)


def summarize(runs):
    rows = [r for run in runs for r in run["rows"]]
    arms = {}
    peak = max(run["peak"] for run in runs)
    for name in rows[0]["arms"]:
        pairs = [(r["arms"][name],r["expected"]) for r in rows]
        peak = max(peak,max(p["peak"] for p,_ in pairs))
        arms[name] = dict(predicted=sum(p["prediction"]==a for p,a in pairs),
                          spoken=sum(p["output"]==a for p,a in pairs),
                          predictions=sum(bool(p["prediction"]) for p,_ in pairs),
                          responses=sum(bool(p["output"]) for p,_ in pairs),
                          cost=sum(p["cost"] for p,_ in pairs)/len(pairs))
    curve = [dict(fast=sum(r["curve"][i]["fast"] for r in rows),
                  correct=sum(r["curve"][i]["prediction"]==r["expected"] for r in rows))
             for i in range(len(UNKNOWN)+1)]
    return dict(peak=peak,total=len(rows),arms=arms,curve=curve)


def evaluate(seeds=range(20)):
    groups = dict(v83=[],v85=[],broken83=[],broken85=[])
    for seed in seeds:
        for cls,version in ((Core83,"83"),(Core85,"85")):
            for broken in (False,True):
                groups[("broken" if broken else "v")+version].append(trial(cls,seed,broken))
        print("V85",seed,flush=True)
    return dict(version=85,groups=groups,summary={k:summarize(v) for k,v in groups.items()})


if __name__=="__main__":
    Path("mara_v85.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

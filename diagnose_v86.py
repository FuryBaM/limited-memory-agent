"""Paired inference on identical V85 memories. No target enters the loop."""
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from diagnose_v77 import UNKNOWN, EXAMPLES
from diagnose_v78 import chain
from mara.dialogue85 import Core85
from mara.dialogue86 import Core86

PATHS = ("off","pulse","scrambled","word")


def fresh(seed=42,cls=Core86):
    return cls(seed=seed,backend="py",precision="int4_sr")


def tasks(seed):
    rng = Random(8600+seed)
    a,b,c = rng.sample("Лена Рита Вера Оля Ира Нина Маша Даша Лиза Анна".split(),3)
    x,y = rng.sample("скрипку книгу лампу вазу чашку кисть куклу гитару сумку карту".split(),2)
    first = rng.choice(("выбирает","покупает","ищет"))
    second = rng.choice(("хранит","несёт","рисует"))
    q = f"Кто {second} то, что {first} {a}?"
    yield [f"{a} {first} {x}.",f"{b} {second} {x}."], [
        ("direct",f"Что {first} {a}?",x),("chain",q,b)]
    yield [f"{a} {first} {x}.",f"{c} {second} {x}."],[("swap",q,c)]
    yield [f"{a} {first} {x}.",f"{b} {second} {y}."],[("missing",q,None)]
    for broken in (False,True):
        lines,questions = chain(seed,broken=broken)
        lines += [f"{n} любит {v}." for n,v in zip(UNKNOWN,EXAMPLES)]
        yield lines,[("broken" if broken else "late",q,None if broken else answer)
                     for q,answer in questions]


def probe(path,q,mode):
    c = Core86.load(path,backend="py")
    c.feedback_path = mode
    t = c.hear(q)
    event = c.loop_event or dict(rounds=0,cost=0.,selected=0,distinct=0)
    return dict(output=t.text,peak=c.memory.peak,**event,total=c.metabolism.last.total_cost)


def trial(seed):
    rows = []
    with TemporaryDirectory() as td:
        path = Path(td)/"start.json"
        for lines,questions in tasks(seed):
            c = fresh(seed,Core85)
            for text in lines:
                c.hear(text)
                c.advance(5)
            c.save(path)
            for name,q,answer in questions:
                rows.append(dict(task=name,question=q,expected=answer,
                                 results={m:probe(path,q,m) for m in PATHS}))
    return dict(seed=seed,rows=rows)


def summarize(runs):
    all_rows = [r for run in runs for r in run["rows"]]
    result = {}
    for task in dict.fromkeys(r["task"] for r in all_rows):
        rows = [r for r in all_rows if r["task"]==task]
        n = len(rows)
        summary = result[task] = dict(total=n,grounded=rows[0]["expected"] is not None)
        for m in PATHS:
            data = [r["results"][m] for r in rows]
            hits = [d["output"]==r["expected"] for d,r in zip(data,rows)]
            base = [r["results"]["off"]["output"]==r["expected"] for r in rows]
            summary[m] = dict(correct=sum(hits),answered=sum(bool(d["output"]) for d in data),
                              gained=sum(h and not b for h,b in zip(hits,base)),
                              lost=sum(b and not h for h,b in zip(hits,base)),
                              peak=max(d["peak"] for d in data),
                              **{k:sum(d[k] for d in data)/n for k in ("rounds","cost","total")})
    return result


def evaluate(seeds=range(20)):
    runs = []
    for seed in seeds:
        runs.append(trial(seed))
        print("V86",seed,flush=True)
    return dict(version=86,training=85,summary=summarize(runs),runs=runs)


if __name__=="__main__":
    Path("mara_v86.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

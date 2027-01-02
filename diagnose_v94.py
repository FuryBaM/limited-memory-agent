"""Literal text and paired sleep controls. Targets exist only in the evaluator."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from mara.dialogue89 import Core89
from mara.dialogue94 import Core94
from mara.language77 import key
from mara.speech94 import contexts


def fresh(seed=42,cls=Core94):
    return cls(seed=seed,backend="py",precision="int4_sr")


def say(c,line):
    t = c.hear(line)
    return dict(input=line,text=t.text,source=t.source,energy=c.energy,peak=c.memory.peak)


def examples(seed):
    rng = Random(seed)
    a,b = rng.sample("Лена Рита Вера Оля Ира Нина Маша Даша Лиза Анна".split(),2)
    x,y = rng.sample("плавать читать рисовать петь гулять танцевать".split(),2)
    pair = [f"{a} любит {x}.",f"{b} любит {y}."]
    name = ["Как тебя зовут?","Меня зовут Мара."]
    yield "cold",[],"Как тебя зовут?",""
    yield "name",name,name[0],name[1]
    yield "paraphrase",name,"Назови своё имя.",name[1]
    yield "phrase",pair,a,f"любит {x}."
    yield "other",pair,b,f"любит {y}."
    yield "question",pair,f"Кто любит {x}?",a
    yield "bridge",["Кто дома?",a,f"Сегодня {a} читает книгу."],"Кто дома?",f"{a} читает книгу."
    yield "novel",["Кто дома?",a,f"{a} читает",f"{b} читает книгу."],"Кто дома?",f"{a} читает книгу."
    yield "mix",[f"Кто дома? {a} любит чай",f"{b} любит чай с мятой."],"Кто дома?",f"{a} любит чай"
    yield "detail",[f"Кто дома? {a} любит чай с мятой.",f"{b} любит чай"],"Кто дома?",f"{a} любит чай с мятой."


def dialogue(seed,cls,lines,prompt,expected,wide=True):
    c = fresh(seed,cls)
    if cls is Core94:
        c.speech.wide = wide
    history = []
    for line in lines:
        history.append(say(c,line))
        c.advance(3)
    row = say(c,prompt)
    return dict(history=history,expected=expected,exact=row["text"]==expected,
                seen=bool(row["text"]) and any(row["text"] in s for s in lines),**row)


def correction(seed):
    _,lines,prompt,_ = list(examples(seed))[3]
    old = lines[0]
    new = prompt+" "+" ".join(lines[1].split()[1:])
    c = fresh(seed)
    history = []
    for s in [old]*4+[new]*3:
        history.append(say(c,s))
        c.advance(5)
    result = dict(history=history,expected=new.partition(" ")[2])
    ctx = contexts([key(t) for t in old.split()[:2]])[0]
    with TemporaryDirectory() as td:
        path = Path(td)/"before.json"
        c.save(path)
        for label in ("before","off","on"):
            clone = Core94.load(path,backend="py")
            clone.speech.enabled = label!="off"
            cost = clone.speech.cost
            if label!="before":
                clone.advance(60)
            weights = clone.speech.rows[ctx][2][:2]
            row = say(clone,prompt)
            result[label] = dict(weights=weights,replay_cost=clone.speech.cost-cost,
                                 exact=row["text"]==result["expected"],**row)
    return result


def trial(seed):
    data = {name:{label:dialogue(seed,cls,lines,prompt,expected,label!="short")
                  for label,cls in (("v89",Core89),("short",Core94),("v94",Core94))}
            for name,lines,prompt,expected in examples(seed)}
    c = fresh(seed)
    say(c,"Рита любит плавать.")
    letters = c.language.complete("Ри")
    spontaneous = [c.listen() for _ in range(12)]
    return dict(seed=seed,dialogue=data,correction=correction(seed),
                letters=letters,spontaneous=spontaneous)


def evaluate(seeds=range(10),workers=2):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("expected at least one seed")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(trial,seeds))
    summary = {task:{m:sum(r["dialogue"][task][m]["exact"] for r in runs)
                     for m in ("v89","short","v94")} for task in runs[0]["dialogue"]}
    correction_hits = {m:sum(r["correction"][m]["exact"] for r in runs)
                       for m in ("before","off","on")}
    return dict(version=94,runs=runs,summary=summary,correction_hits=correction_hits,
                initiated=sum(any(r["spontaneous"]) for r in runs))


if __name__=="__main__":
    Path("mara_v94.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

"""Offline audience experiment. Only the simulator sees the response schedule."""
from random import Random
from statistics import mean
import json
from pathlib import Path

from diagnose_v89 import fresh, scenes
from mara.initiative90 import Initiative

ROLES = ("always","useful","related","random")
MODES = ("social","frozen","shuffle","task")
IDS = ("A","B","C","D")


def proposals(seed):
    # No audience is present during construction of this shared synthetic corpus.
    pool = []
    for lines,qs in list(scenes(seed))[:3]:
        c = fresh(seed)
        for statement in lines:
            c.hear(statement)
            c.advance(5)
        for task,q,expected in qs:
            cue,margin = c.areas.excite(c.language,q,c.energy,c.spread80)
            word = c.motor.plan(cue)
            # Strength of the supported pair and the motor winner.
            support = margin*(1-c.unresolved(q))
            pool.append(dict(task=task,word=word,support=support,
                             useful=bool(word and word==expected),
                             related=bool(word and expected and any(
                                 word.casefold() in line.casefold().strip(".").split() for line in lines))))
    return pool


def session(seed,pool,mode,length):
    agent = Initiative(IDS,seed+3000,plastic=mode!="frozen")
    env = Random(seed+4000)
    roles = list(ROLES)
    env.shuffle(roles)
    events = []
    for t in range(2*length):
        if t==length:
            roles = roles[1:]+roles[:1]
        item = env.choice(pool)
        answers = (True,item["useful"],item["related"],env.random()<.5)
        permutation = env.sample(ROLES,4)
        agent.advance()
        sid,token = agent.choose(item["support"],len(item["word"]))
        role = reaction = None
        if sid:
            role = roles[IDS.index(sid)]
            source = permutation[IDS.index(sid)] if mode=="shuffle" else role
            reaction = answers[ROLES.index(source)]
            agent.settle(sid,token,float(item["useful"] if mode=="task" else reaction))
        events.append(dict(sid=sid,role=role,reaction=reaction,useful=item["useful"],
                           related=item["related"],energy=agent.energy,reserve=agent.reserve.level))
    return events


def summarize(events):
    counts = {}
    for role in ROLES:
        chosen = [e for e in events if e["role"]==role]
        row = counts[role] = dict(sent=len(chosen),useful=sum(e["useful"] for e in chosen),
                                  unrelated=sum(not e["related"] for e in chosen))
        for reacted,label in ((False,"ignored"),(True,"answered")):
            follow = [a["sid"]==b["sid"] for a,b in zip(events,events[1:])
                      if a["role"]==role and a["reaction"] is reacted]
            row[label] = [sum(follow),len(follow)]
    return dict(counts=counts,slots=len(events),silent=sum(not e["sid"] for e in events),
                energy=mean(e["energy"] for e in events),reserve=mean(e["reserve"] for e in events))


def aggregate(rows):
    slots = sum(r["slots"] for r in rows)
    result = dict(slots=slots,silent=sum(r["silent"] for r in rows)/slots,
                  energy=mean(r["energy"] for r in rows),reserve=mean(r["reserve"] for r in rows))
    for role in ROLES:
        data = [r["counts"][role] for r in rows]
        n = sum(d["sent"] for d in data)
        row = result[role] = dict(sent=n,share=n/slots)
        for k in ("useful","unrelated"):
            row[k] = sum(d[k] for d in data)/n if n else None
        for k in ("ignored","answered"):
            hits,total = (sum(d[k][i] for d in data) for i in range(2))
            row[k] = dict(hits=hits,total=total,rate=hits/total if total else None)
    return result


def evaluate(seeds=range(20),length=400):
    windows = {"before":(length//2,length),"switch":(length,length+length//10),
               "after":(length+length//2,2*length)}
    seeds = list(seeds)
    if not seeds or length<10:
        raise ValueError("expected seeds and at least ten slots per phase")
    pool = [item for seed in seeds for item in proposals(seed)]
    runs = []
    for seed in seeds:
        row = dict(seed=seed)
        for mode in MODES:
            events = session(seed,pool,mode,length)
            row[mode] = {k:summarize(events[a:b]) for k,(a,b) in windows.items()}
        runs.append(row)
    summary = {m:{k:aggregate([r[m][k] for r in runs]) for k in windows} for m in MODES}
    return dict(version=90,length=length,pool=pool,runs=runs,summary=summary)


if __name__=="__main__":
    Path("mara_v90.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

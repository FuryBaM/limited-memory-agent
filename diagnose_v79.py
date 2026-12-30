"""Matched policy probes plus real dialogue with elapsed time and delayed credit."""
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean
import json

from diagnose_v78 import chain
from mara.allocation79 import Allocation, SEARCH
from mara.dialogue79 import Core79

ENERGIES = (0., .02, .05, .1, .2, .35, .5, .75, 1.)


def fresh(seed=42):
    return Core79(seed=seed, backend="py", precision="int4_sr")


def stream(seed):
    lines, questions = chain(seed)
    # Exposure to descriptions, then interleaved echoes and external continuations.
    rng = Random(7900+seed)
    events = list(lines)
    pairs = [(q, a+".") for q, a in questions]*2
    pairs += [(text, text) for text in rng.sample(lines, 4)]
    rng.shuffle(pairs)
    return events + [line for pair in pairs for line in pair]


def probes(policy, known):
    write = policy.price
    equal = (write+SEARCH)/2
    prices = {"normal": dict(write=write, search=SEARCH),
              "equal": dict(write=equal, search=equal),
              "swapped": dict(write=SEARCH, search=write)}
    results = {}
    for name, price in prices.items():
        result = []
        for energy in ENERGIES:
            bids = policy.bids(known, energy, price)
            result.append(max(bids, key=bids.get))
        results[name] = result
    return results


def trial(seed, pause, warm=False):
    core = fresh(seed)
    events = stream(seed)
    if warm:
        # Controlled initial language state only. No questions or rewards.
        for line in events[:10]:
            core.language.learn(line)
    rows = []
    for i, text in enumerate(events):
        if i:
            core.advance(pause)
        price = core.allocation.price
        turn = core.hear(text)
        decision = core.last_operation
        bill = core.metabolism.last
        if decision is None:
            raise AssertionError("expected an available language channel")
        # Reuse pre-commit price. Outcome estimates change only at the start
        # of a turn, before the bids. No energy is assigned to the live core.
        view = Allocation()
        view.values = core.allocation.values
        view.price = price
        matches = probes(view, decision["known"])
        rows.append(dict(**decision, text=text, output=turn.text, after=core.energy,
                         price=price, dw=bill.dw_language, charged=bill.total_cost,
                         probes=matches))
    return dict(seed=seed, pause=pause, warm=warm, peak=core.memory.peak, rows=rows)


def counts(actions):
    c = Counter(actions)
    return dict(write=c["write"], search=c["search"], save=c["save"])


def evaluate(seeds=range(20), pauses=(0, 1, 5)):
    runs = []
    for seed in seeds:
        runs.extend(trial(seed, p) for p in pauses)
        runs.append(trial(seed, 5, warm=True))
        print("V79", seed, flush=True)
    rows = [r for run in runs if not run["warm"] for r in run["rows"]]
    paired = {name:[dict(energy=e, **counts(r["probes"][name][i] for r in rows))
                    for i,e in enumerate(ENERGIES)] for name in ("normal","equal","swapped")}
    live = []
    for pause, warm in [(p,False) for p in pauses] + [(5,True)]:
        subset = [r for run in runs if run["pause"]==pause and run["warm"]==warm for r in run["rows"]]
        credits = [r["credit"] for r in subset if r["credit"]]
        live.append(dict(seconds=pause, warm=warm, total=len(subset), energy=mean(r["energy"] for r in subset),
                         **counts(r["op"] for r in subset),
                         rejected=sum("rejected_cost" in r for r in subset),
                         spoken=sum(bool(r["output"]) for r in subset),
                         dw=mean(r["dw"] for r in subset),
                         credit={op:dict(n=len(g), improved=sum(x>0 for x in g), worse=sum(x<0 for x in g), mean=mean(g) if g else None)
                                 for op in ("write","search")
                                 for g in [[c["gain"] for c in credits if c["op"]==op]]}))
    return dict(version=79, search_cost=SEARCH, total=len(rows), paired=paired, live=live,
                peak=max(run["peak"] for run in runs), runs=runs)


if __name__ == "__main__":
    Path("mara_v79.json").write_text(json.dumps(evaluate(), ensure_ascii=False, allow_nan=False),
                                     encoding="utf8")

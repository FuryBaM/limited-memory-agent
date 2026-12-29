"""Compare real forecast quality, decision outcomes and search cost separately."""
import json
from pathlib import Path
from diagnose_v66 import (Routes, MetabolicConfig, select, NAMES, available, status,
                          CASES, avg, series, compare, baseline)
from diagnose_v67 import fresh as contextual
from mara.dialogue65 import GAMMA
from mara.dialogue68 import Core68, INPUTS, DEPTH, loss

POLICIES = ("plan","context","fixed","plastic")


def fresh(seed=42,precision="int4_sr",**kw):
    return Core68(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def run(policy,seed,setting):
    options = dict(price=setting[2],mode="off")
    if policy=="plan":
        agent = baseline(seed,policy="plan",**options)
    elif policy=="context":
        agent = contextual(seed,**options)
    else:
        agent = fresh(seed,learn_depth=policy=="plastic",**options)
    levels = [[] for _ in range(DEPTH)]

    def measure(c,decision,g,h):
        # Full routes have two transitions before the terminal reward.
        target = (GAMMA**2*g,GAMMA**2*h)
        final = loss(dict(decision.values)[decision.action],target)
        metrics = dict(loss=final)
        if isinstance(c,Core68):
            assert len(c.feedback)==decision.depth
            for i,item in enumerate(c.feedback):
                levels[i].append(item)
            initial = c.feedback[0]["old"] if c.feedback else final
            metrics.update(initial=initial,improvement=initial-final,
                           net_improvement=initial-final-decision.cost,
                           partial=decision.cost-sum(x["cost"] for x in c.feedback))
        return metrics

    trial,rows = series(policy,seed,*setting,agent=agent,monitor=measure)
    if isinstance(agent,Core68):
        trial["margins"] = agent.margins
    return trial,rows,levels


def evaluate(seeds=range(40)):
    seeds = list(seeds)
    results = {}
    for case,setting in CASES.items():
        print(case,len(seeds),flush=True)
        runs = results[case] = {}
        for policy in POLICIES:
            trials = []
            buckets = [[] for _ in range(18)]
            levels = [[] for _ in range(DEPTH)]
            for seed in seeds:
                trial,rows,passes = run(policy,seed,setting)
                trials.append(trial)
                for i,r in rows:
                    buckets[i//10].append(r)
                for bucket,samples in zip(levels,passes):
                    bucket.extend(samples)
            runs[policy] = dict(trials=trials,peak=max(t["peak"] for t in trials),
                                curve=[avg(b) if b else None for b in buckets],
                                levels=[dict(count=len(b),**avg(b)) for b in levels if b],
                                **{k:avg([t[k] for t in trials]) for k in ("avg","early")})
        for metric in ("avg","early"):
            def samples(key):
                return [{"avg":t[metric]} for t in runs[key]["trials"]]
            runs["plastic"][metric+"_paired"] = {
                key:compare(samples("plastic"),samples(key)) for key in POLICIES[:-1]}
    return dict(version=68,selected=NAMES[select("auto")],seeds=seeds,features=INPUTS,
                settings=CASES,scenarios=results)


if __name__=="__main__":
    Path("mara_v68.json").write_text(json.dumps(evaluate(),allow_nan=False,separators=(",",":")),encoding="utf8")

"""Paired test of contextual versus constant depth values."""
import json
from pathlib import Path
from diagnose_v66 import (Routes, MetabolicConfig, select, NAMES, available, status,
                          CASES, avg, series, compare)
from mara.dialogue67 import Core67, FEATURES

POLICIES = ("plan","learned","constant","context")


def fresh(seed=42,precision="int4_sr",**kw):
    return Core67(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def evaluate(seeds=range(40)):
    seeds = list(seeds)
    results = {}
    for case,setting in CASES.items():
        print(case,len(seeds),flush=True)
        runs = results[case] = {}
        for policy in POLICIES:
            trials = []
            buckets = [[] for _ in range(18)]
            for seed in seeds:
                agent = None
                if policy in ("context","constant"):
                    agent = fresh(seed,contextual=policy=="context",price=setting[2],mode="off")
                trial,rows = series(policy,seed,*setting,agent=agent)
                trial.pop("estimates",None)
                if agent:
                    trial["weights"] = agent.weights
                trials.append(trial)
                for i,r in rows:
                    buckets[i//10].append(r)
            runs[policy] = dict(trials=trials,peak=max(t["peak"] for t in trials),
                                curve=[avg(b) if b else None for b in buckets],
                                **{k:avg([t[k] for t in trials]) for k in ("avg","early")})
        for metric in ("avg","early"):
            def samples(key):
                return [{"avg":t[metric]} for t in runs[key]["trials"]]
            runs["context"][metric+"_paired"] = {
                key:compare(samples("context"),samples(key)) for key in POLICIES[:-1]}
    return dict(version=67,selected=NAMES[select("auto")],seeds=seeds,features=FEATURES,
                settings=CASES,scenarios=results)


if __name__=="__main__":
    Path("mara_v67.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

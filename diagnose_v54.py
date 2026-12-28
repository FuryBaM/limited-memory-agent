"""Paired native vs packed V53 trajectories with independent rounding streams."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from random import Random
from functools import partial
from statistics import mean
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from diagnose_v49 import status
from diagnose_v53 import run
from mara.dialogue53 import Core53
from mara.dialogue54 import Core54
from mara.metabolism import MetabolicConfig


def fresh(seed=42, precision="mixed", rounding_seed=None, cls=Core54):
    core = cls(seed=seed, backend="py", precision=precision,
               metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))
    if precision == "int4_sr" and rounding_seed is not None:
        core.rounding = Random(rounding_seed)
    return core


def experiment(job):
    seed, label, mode, rounding, sliced = job
    factory = partial(fresh, rounding_seed=rounding, cls=Core54 if sliced else Core53)
    start = perf_counter()
    row = run(seed, mode, factory)[2]
    row["seconds"] = perf_counter()-start
    return seed,label,row


def behavior(seeds=range(5100,5108), rounding=(101,202,303), workers=2):
    arms = [("fp32","fp32",None,False),("packed","int4",None,False),("planes","int4",None,True),
            ("mixed53","mixed",None,False),("mixed54","mixed",None,True)]
    for r in rounding:
        arms.extend([(f"sr53_{r}","int4_sr",r,False),(f"sr54_{r}","int4_sr",r,True)])
    pairs = {s:{} for s in seeds}
    jobs = [(s,*a) for s in pairs for a in arms]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed,label,row in pool.map(experiment,jobs):
            pairs[seed][label] = row
    return pairs


def summarize(pairs):
    summary = {}
    for name in next(iter(pairs.values())):
        reference = {"planes":"packed","mixed54":"mixed53"}.get(name,name.replace("sr54_", "sr53_"))
        rows = list(pairs.values())
        points = [(p[reference][case][i],p[name][case][i]) for p in rows
                  for case in ("reverse","stable") for i in range(13)]
        turns = [(a,b) for a,b in points if "answer" in a]
        summary[name] = dict(
            reference=reference, answers=len(turns),
            different=sum(a["answer"]!=b["answer"] for a,b in turns),
            max_error_delta=max(abs(a["error"]-b["error"]) for a,b in turns),
            max_activity_delta=max(abs(a["activity"]-b["activity"]) for a,b in points),
            fp32_diff=sum(p["fp32"][case][i]["answer"]!=p[name][case][i]["answer"]
                          for p in rows for case in ("reverse","stable") for i in range(12)),
            seconds=sum(p[name]["seconds"] for p in rows),
            payload=mean(p[name]["reverse_bytes"] for p in rows),
            activity=[mean(p[name]["reverse"][i]["activity"] for p in rows) for i in range(13)],
            inhibition=[mean(p[name]["reverse"][i]["inhibition"] for p in rows) for i in range(13)])
    return summary


def bench():
    import os
    import subprocess
    native = Path(__file__).resolve().parent/"native"
    with TemporaryDirectory() as d:
        exe = Path(d)/"bench54"
        subprocess.run([os.getenv("CXX","c++"), "-O2", "-std=c++17", "-ffp-contract=off",
                        str(native/"bitslice.cpp"), str(native/"bench54.cpp"), "-o", str(exe)], check=True)
        lines = subprocess.check_output([str(exe)], text=True).splitlines()
    data = {}
    for line in lines:
        n,i,size,hot,full,checksum = line.split()
        name = ("fp32","packed","planes","planes_sr","hybrid")[int(i)]
        data.setdefault(n,{})[name] = dict(bytes=int(size), hot_us=float(hot),
                                           full_us=float(full), checksum=int(checksum))
    for row in data.values():
        if len({r["checksum"] for k,r in row.items() if k!="planes_sr"}) != 1:
            raise AssertionError("deterministic kernel mismatch")
    return data


def evaluate(seeds=range(5100,5108), workers=2):
    benchmark = bench()
    pairs = behavior(seeds, workers=workers)
    return dict(version=54, pairs=pairs, summary=summarize(pairs), benchmark=benchmark)


if __name__ == "__main__":
    Path("mara_v54.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

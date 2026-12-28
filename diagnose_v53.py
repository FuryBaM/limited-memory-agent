"""Paired V52 protocol. Each arm quantizes from the first observed pair."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from diagnose_v49 import status
from diagnose_v52 import trial
from mara.dialogue53 import Core53, MODES
from mara.metabolism import MetabolicConfig


def fresh(seed=42, precision="mixed"):
    return Core53(seed=seed, backend="py", precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def run(seed, mode, factory=fresh):
    rng = Random(seed)
    words = ["".join(rng.choices("абвгдежзиклмнопрстуфхцчшыэюя", k=6)) for _ in range(6)]
    a, b, mid, end, other, lure = words
    c = factory(seed, mode)
    c.hear(other)
    c.hear(lure)
    c.advance(7)
    for w in (a, b, mid, end):
        c.hear(w)
    c.advance(80)
    h = c.hypotheses(a)
    result = dict(near=h.get(mid, 0.), far=h.get(end, 0.), unrelated=h.get(lure, 0.),
                  confidence=c.event_type(c, "A", a).read("@next42", a)[1].confidence)
    with TemporaryDirectory() as folder:
        path = Path(folder)/"state.json"
        c.save(path)
        result["recall"] = type(c).load(path, backend="py").hear(a).text == b
        for case, targets in (("reverse", [lure]*6+[end]*6), ("stable", [end]*12)):
            copy = type(c).load(path, backend="py")
            result[case] = trial(copy, a, end, targets)
            result[case+"_bytes"] = copy.payload()
    return seed, mode, result


def evaluate(seeds=range(5100, 5116), modes=MODES, workers=2):
    from concurrent.futures import ProcessPoolExecutor
    seeds = list(seeds)
    jobs = [(s,m) for s in seeds for m in modes]
    pairs = {s:{} for s in seeds}
    if workers == 1:
        results = [run(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run, *zip(*jobs)))
    for seed, mode, data in results:
        pairs[seed][mode] = data
    summary = {}
    for mode in modes:
        rows = [p[mode] for p in pairs.values()]
        s = summary[mode] = {k:mean(r[k] for r in rows) for k in
                            ("near","far","unrelated","confidence","recall","reverse_bytes","stable_bytes")}
        for case in ("reverse", "stable"):
            curves = [r[case] for r in rows]
            s[case] = {k:[mean(p[k] for p in step) for step in zip(*curves) if k in step[0]]
                       for k in ("activity","inhibition","correct","silent","error","energy")}
    return dict(version=53, pairs=pairs, summary=summary)


if __name__ == "__main__":
    report = evaluate()
    Path("mara_v53.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")

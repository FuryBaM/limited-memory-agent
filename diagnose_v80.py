"""Matched first questions and repeats with no supplied answers."""
import json
from copy import deepcopy
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from diagnose_v78 import chain
from mara.dialogue79 import Core79
from mara.dialogue80 import Core80

MODES = ("v79", "local", "no_modulation", "no_spread")


def fresh(seed=42):
    return Core80(seed=seed, backend="py", precision="int4_sr")


def configure(core, mode):
    if mode != "v79":
        core.spread80 = mode != "no_spread"
        core.feedback80 = mode != "no_modulation"
    return core


def observe(core, text):
    energy = core.energy
    turn = core.hear(text)
    bill = core.metabolism.last
    return dict(text=text, energy=energy, after=core.energy, output=turn.text, source=turn.source,
                dw=bill.dw_language, search_cost=bill.search_cost, total=bill.total_cost,
                activity=getattr(core, "activity80", None))


def trial(seed, mode, pause=5., **world):
    lines, questions = chain(seed, **world)
    cls = Core79 if mode == "v79" else Core80
    core = configure(cls(seed=seed, backend="py", precision="int4_sr"), mode)
    history = []
    for line in lines:
        history.append(observe(core, line))
        core.advance(pause)
    peak = core.memory.peak
    probes = []
    with TemporaryDirectory() as td:
        path = Path(td)/"trained.json"
        core.save(path)
        for q, expected in questions:
            branch = configure(cls.load(path, backend="py"), mode)
            # V79 did not serialize the previous cue. Preserve it for both arms.
            if mode == "v79":
                branch._last_cue = core._last_cue.copy()
            if branch._last_cue != core._last_cue:
                raise AssertionError("previous input lost during restore")
            # Same live session, not a restart. Never restore external action tokens.
            for sid, original in core.memory.speakers.items():
                speaker = branch.memory.speakers[sid]
                speaker.pending_turn = deepcopy(original.pending_turn)
                speaker.recent_replies = original.recent_replies
            first = observe(branch, q)
            branch.advance(pause)
            repeat = observe(branch, q)
            peak = max(peak, branch.memory.peak)
            probes.append(dict(expected=expected, first=first, repeat=repeat))
    return dict(seed=seed, mode=mode, history=history, probes=probes, peak=peak)


def summary(group):
    def normalize(s):
        return s.casefold().strip(" .?!")
    def score(stage):
        probes = [(q[stage], q["expected"]) for run in group for q in run["probes"]]
        result = dict(total=len(probes), correct=sum(normalize(p["output"])==e for p,e in probes),
                      silent=sum(not p["output"] for p,e in probes),
                      energy=mean(p["energy"] for p,e in probes))
        result["wrong"] = result["total"] - result["correct"] - result["silent"]
        if group[0]["mode"] != "v79":
            active = [(p["activity"],e) for p,e in probes if p["activity"]]
            result.update(predicted=sum(normalize(a["prediction"])==e for a,e in active),
                          concurrent=sum(a["flux"]>0 and a["packed"]>0 for a,e in active),
                          depth=mean(a["depth"] for a,e in active),
                          support=mean(a["support"] for a,e in active))
        return result
    rows = [row for run in group for row in run["history"]]
    return dict(first=score("first"), repeat=score("repeat"), peak=max(r["peak"] for r in group),
                mean_dw=mean(r["dw"] for r in rows),
                drift=mean((r["activity"] or {}).get("drift",0.) for r in rows))


def evaluate(seeds=range(20)):
    groups = {k:[] for k in (*MODES, "reverse", "broken")}
    for seed in seeds:
        for name, group in groups.items():
            mode = name if name in MODES else "local"
            group.append(trial(seed, mode, reverse=name=="reverse", broken=name=="broken"))
        print("V80", seed, flush=True)
    return dict(version=80, pause=5, summary={k:summary(g) for k,g in groups.items()}, groups=groups)


if __name__ == "__main__":
    Path("mara_v80.json").write_text(json.dumps(evaluate(), ensure_ascii=False, allow_nan=False),encoding="utf8")

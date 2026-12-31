"""Compare communication routes under the same ten external descriptions."""
from functools import partial
import json
from pathlib import Path

from diagnose_v81 import Core81, trial, summarize
from mara.areas82 import PATHS
from mara.dialogue82 import Core82


def fresh(seed=42, disabled=(), **kwargs):
    core = Core82(seed=seed, **{"backend":"py","precision":"int4_sr",**kwargs})
    core.areas.disabled.update(disabled)
    return core


ARMS = dict(v81=Core81, v82=Core82, indirect=partial(fresh,disabled=("wb",)),
            direct=partial(fresh,disabled=("wm","mb")),
            disconnected=partial(fresh,disabled=PATHS))


def evaluate(seeds=range(20)):
    groups = {k:[] for k in (*ARMS,"reverse","broken")}
    for seed in seeds:
        for name, runs in groups.items():
            runs.append(trial(ARMS.get(name,Core82),seed,
                              reverse=name=="reverse", broken=name=="broken"))
        print("V82", seed, flush=True)
    return dict(version=82, pause=5, groups=groups,
                summary={k:summarize(g) for k,g in groups.items()})


if __name__=="__main__":
    Path("mara_v82.json").write_text(json.dumps(evaluate(), ensure_ascii=False, allow_nan=False),
                                     encoding="utf8")

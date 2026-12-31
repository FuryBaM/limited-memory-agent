"""Hold questions fixed while changing only the evaluator's preferred outcome."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnose_v88 import DopaminePolicy, prepare, scenes, trial


def evaluate(training=range(200,206),testing=range(300,320)):
    policies = {k:DopaminePolicy() for k in ("person","object")}
    results = []
    with TemporaryDirectory() as td:
        path = Path(td)/"episode.json"
        for learning,seeds in ((True,training),(False,testing)):
            for seed in seeds:
                facts,qs = next(scenes(seed))
                _,question,person = qs[1]
                targets = dict(person=person,object=qs[0][2])
                prepare(seed,path,facts)
                sample = dict(seed=seed,question=question,targets=targets)
                for mode,policy in policies.items():
                    sample[mode] = trial(path,"pulse",policy,question,targets[mode],learning)
                if not learning:
                    results.append(sample)
    return dict(rows=results,summary={
        mode:dict(correct=sum(r[mode]["output"]==r["targets"][mode] for r in results),
                  total=len(results),rounds=sum(r[mode]["rounds"] for r in results)/len(results))
        for mode in policies})


if __name__=="__main__":
    report = evaluate()
    print(report["summary"])
    Path("reward88.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")

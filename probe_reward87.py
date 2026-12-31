"""Causal control: reward the object or the person after the same question."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnose_v87 import prepare, probe, scenes
from mara.dialogue87 import Policy


def evaluate(training=range(200,206),testing=range(300,320)):
    policies = {k:Policy() for k in ("person","object")}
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
                    c,row = probe(path,question,policy if learning else Policy.restore(policy.dump()))
                    token = c.action_token("A")
                    if learning and token:
                        success = row["output"]==targets[mode]
                        c.outcome("A",token,float(success),float(not success))
                    sample[mode] = row
                if not learning:
                    results.append(sample)
    return dict(rows=results,summary={
        mode:dict(correct=sum(r[mode]["output"]==r["targets"][mode] for r in results),
                  total=len(results),rounds=sum(r[mode]["rounds"] for r in results)/len(results))
        for mode in policies})


if __name__=="__main__":
    report = evaluate()
    print(report["summary"])
    Path("reward87.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")

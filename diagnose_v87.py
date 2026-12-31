"""Train only the decision weights across episodes. Test on held-out seeds."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from diagnose_v86 import tasks
from mara.dialogue85 import Core85
from mara.dialogue86 import Core86
from mara.dialogue87 import Core87, Policy


def fresh(seed=42):
    return Core87(seed=seed,backend="py",precision="int4_sr")


def scenes(seed):
    for lines,qs in tasks(seed):
        if qs[0][0]=="direct":
            _,question,answer = qs[0]
            qs.append(("long_direct","Скажи мне пожалуйста "+question.lower(),answer))
        yield lines,qs


def prepare(seed,path,lines):
    c = Core85(seed=seed,backend="py",precision="int4_sr")
    for line in lines:
        c.hear(line)
        c.advance(5)
    c.save(path)


def probe(path,q,policy=None,legacy=False):
    cls = Core86 if legacy else Core87
    c = cls.load(path,backend="py")
    if policy is not None:
        c.echo_policy = policy
    t = c.hear(q)
    event = c.loop_event or dict(rounds=0,cost=0.)
    row = dict(output=t.text,rounds=event["rounds"],echo=event["cost"],
               total=c.metabolism.last.total_cost,peak=c.memory.peak)
    return c,row


def train(seeds):
    policy = Policy()
    history = []
    with TemporaryDirectory() as td:
        path = Path(td)/"train.json"
        for seed in seeds:
            rng = Random(8700+seed)
            cases = list(scenes(seed))
            rng.shuffle(cases)
            for lines,qs in cases:
                prepare(seed,path,lines)
                rng.shuffle(qs)
                for task,q,expected in qs:
                    c,row = probe(path,q,policy)
                    token = c.action_token("A")
                    correct = row["output"]==expected
                    if token:
                        c.outcome("A",token,float(correct),float(not correct))
                    history.append(dict(seed=seed,task=task,correct=correct,
                                        feedback=bool(token),**row))
            print("train",seed,flush=True)
    return policy,history


def test_seed(args):
    seed,weights = args
    results = []
    with TemporaryDirectory() as td:
        path = Path(td)/"test.json"
        for lines,qs in scenes(seed):
            prepare(seed,path,lines)
            for task,q,expected in qs:
                row = dict(task=task,seed=seed,question=q,expected=expected)
                for name in ("v86","cold","trained"):
                    isolated = Policy.restore(weights) if name=="trained" else None
                    _,row[name] = probe(path,q,isolated,name=="v86")
                results.append(row)
    return results


def summarize(rows,modes=("v86","cold","trained")):
    summary = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        group = [r for r in rows if r["task"]==task]
        n = len(group)
        result = summary[task] = dict(total=n,grounded=group[0]["expected"] is not None)
        for name in modes:
            data = [r[name] for r in group]
            result[name] = dict(correct=sum(r[name]["output"]==r["expected"] for r in group),
                                answers=sum(bool(d["output"]) for d in data),
                                peak=max(d["peak"] for d in data),
                                **{k:sum(d[k] for d in data)/n for k in ("echo","rounds","total")})
    return summary


def evaluate(training=range(100,108),testing=range(40,60),workers=2):
    training,testing = list(training),list(testing)
    if set(training)&set(testing):
        raise ValueError("overlapping seeds")
    policy,history = train(training)
    jobs = [(seed,policy.dump()) for seed in testing]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(test_seed,jobs):
            rows.extend(result)
            print("test",result[0]["seed"],flush=True)
    return dict(version=87,training=history,policy=policy.dump(),rows=rows,summary=summarize(rows))


if __name__=="__main__":
    Path("mara_v87.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

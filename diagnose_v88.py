"""Paired decision learning with and without the phasic dopamine projection."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from diagnose_v87 import prepare, scenes, summarize
from mara.dialogue87 import Core87, Policy
from mara.dialogue88 import Core88, DopaminePolicy

MODES = ("direct87","off","pulse")


def fresh(seed=42):
    return Core88(seed=seed,backend="py",precision="int4_sr")


def trial(path,mode,policy,q,expected,train):
    cls = Core87 if mode=="direct87" else Core88
    c = cls.load(path,backend="py")
    c.echo_policy = policy
    if cls is Core88:
        c.dopamine_enabled = mode!="off"
    t = c.hear(q)
    event = c.loop_event or dict(rounds=0,cost=0.)
    row = dict(output=t.text,rounds=event["rounds"],echo=event["cost"],
               total=c.metabolism.last.total_cost,peak=c.memory.peak)
    if train:
        token = c.action_token("A")
        correct = t.text==expected
        if token:
            c.outcome("A",token,float(correct),float(not correct))
        row.update(feedback=bool(token),correct=correct,
                   modulation=getattr(c,"last_modulation",None))
    return row


def run(seed,path,policies,train):
    rng = Random(8700+seed)
    cases = list(scenes(seed))
    if train:
        rng.shuffle(cases)
    rows = []
    for lines,qs in cases:
        prepare(seed,path,lines)
        if train:
            rng.shuffle(qs)
        for task,q,expected in qs:
            row = dict(task=task,seed=seed,question=q,expected=expected)
            for mode in MODES:
                row[mode] = trial(path,mode,policies[mode],q,expected,train)
            rows.append(row)
    return rows


def test_seed(args):
    seed,policies = args
    with TemporaryDirectory() as td:
        return run(seed,Path(td)/"test.json",policies,False)


def evaluate(training=range(100,108),testing=range(40,60),workers=2):
    training,testing = list(training),list(testing)
    if set(training)&set(testing):
        raise ValueError("overlapping seeds")
    policies = dict(direct87=Policy(),off=DopaminePolicy(),pulse=DopaminePolicy())
    history,rows = [],[]
    with TemporaryDirectory() as td:
        for seed in training:
            history.extend(run(seed,Path(td)/"train.json",policies,True))
            print("train",seed,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(test_seed,[(seed,policies) for seed in testing]):
            rows.extend(result)
            print("test",result[0]["seed"],flush=True)
    return dict(version=88,training=history,policy=policies["pulse"].weights,
                off_policy=policies["off"].weights,rows=rows,summary=summarize(rows,MODES))


if __name__=="__main__":
    Path("mara_v88.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

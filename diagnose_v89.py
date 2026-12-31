"""Paired decision learning with and without the phasic dopamine projection."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from diagnose_v87 import prepare, scenes, summarize
from mara.dialogue88 import Core88, DopaminePolicy
from mara.dialogue89 import Core89, Reserve, MODES as BRANCHES

MODES = ("v88",)+BRANCHES


def fresh(seed=42,mode="verified"):
    return Core89(seed=seed,backend="py",precision="int4_sr",mode=mode)


def stress():
    supply = Reserve()
    rows = []
    for t in range(121):
        supply.recover(1,.8)
        demand = .25 if t<30 or t>=90 else 0.
        pulse = supply.release(demand)
        rows.append(dict(t=t,demand=demand,pulse=pulse,reserve=supply.level))
    return rows


def no_feedback():
    """Repeated isolated decisions with no outcome and no clock advance."""
    results = {}
    with TemporaryDirectory() as td:
        path = Path(td)/"repeat.json"
        lines,qs = next(scenes(0))
        prepare(0,path,lines)
        for mode in BRANCHES:
            policy = DopaminePolicy()
            supply = Reserve()
            samples = results[mode] = []
            for _ in range(12):
                c = Core89.load(path,backend="py")
                c.mode89,c.echo_policy,c.reserve = mode,policy,supply
                c.hear(qs[1][1])
                ev = c.last_modulation or {}
                samples.append(dict(reserve=supply.level,pulse=ev.get("signal",0.),
                                    dw=ev.get("dw",0.)))
    return results


def trial(path,mode,state,q,expected,train):
    cls = Core88 if mode=="v88" else Core89
    c = cls.load(path,backend="py")
    policy,supply = state
    c.echo_policy = policy if train else DopaminePolicy(weights=policy.weights)
    if cls is Core89:
        c.mode89 = mode
        c.reserve = Reserve(supply.level)
    t = c.hear(q)
    immediate = c.last_modulation
    event = c.loop_event or dict(rounds=0,cost=0.)
    row = dict(output=t.text,rounds=event["rounds"],echo=event["cost"],
               total=c.metabolism.last.total_cost,peak=c.memory.peak)
    if train:
        token = c.action_token("A")
        correct = t.text==expected
        if token:
            c.outcome("A",token,float(correct),float(not correct))
        if cls is Core89:
            supply.level = c.reserve.level
            supply.recover(1.,c.energy)
        row.update(immediate=immediate,reserve=supply.level,feedback=bool(token),correct=correct,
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
    policies = {m:(DopaminePolicy(),Reserve()) for m in MODES}
    history,rows = [],[]
    with TemporaryDirectory() as td:
        for seed in training:
            history.extend(run(seed,Path(td)/"train.json",policies,True))
            print("train",seed,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(test_seed,[(seed,policies) for seed in testing]):
            rows.extend(result)
            print("test",result[0]["seed"],flush=True)
    return dict(version=89,training=history,stress=stress(),no_feedback=no_feedback(),
                weights={m:p.weights for m,(p,_) in policies.items()},
                rows=rows,summary=summarize(rows,MODES))


if __name__=="__main__":
    Path("mara_v89.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

"""V84: paired interventions on V83 snapshots. Never patch the live learner."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnose_v77 import UNKNOWN, EXAMPLES
from diagnose_v78 import chain
from mara.dialogue83 import Core83
from mara.language77 import key, spans
from mara.language80 import Contact

ARMS = ("before","knockout","idle","late","weights","traces","remove","one","neutral","literal")


def fresh(seed=42):
    return Core83(seed=seed,backend="py",precision="int4_sr")


def phrase_id(q):
    # Defined by the diagnostic grammar only. No answer or role enters Core83.
    return key(" ".join(spans(q)[1:-1]))


def literal_questions(lines, questions):
    # Original subject and verb, without the last word of the description.
    predicates = ("любит","умеет")
    return ["Что "+" ".join(spans(line)[:2])+"?"
            for verb in predicates for line in lines
            if spans(line)[1]==verb and spans(questions[0][0])[-1].startswith(spans(line)[0])]


def intervene(layer,old,focus,arm):
    if arm not in ARMS:
        raise ValueError("unknown intervention")
    removed = None
    if arm=="weights":
        # Character IDs are append-only. Keep the current alphabet for new cues.
        if not layer.alphabet.startswith(old.alphabet):
            raise ValueError("incompatible character IDs")
        layer.weights = deepcopy(old.weights)
        layer.context = deepcopy(old.context)
    elif arm=="traces":
        layer.traces = old.traces.copy()
        layer.contacts = deepcopy(old.contacts)
    elif arm=="knockout":
        removed = focus
    elif arm in ("remove","one","neutral") and focus not in layer.traces:
        # Make exactly the same hole in both controls. No extra trace slot.
        if len(layer.traces)>=layer.trace_capacity:
            removed = min((x for x in layer.traces if x not in old.traces),
                          key=lambda x:layer.traces[x][1])
    if removed is not None:
        del layer.traces[removed]
        del layer.contacts[removed]
    if arm in ("one","neutral") and focus not in layer.traces:
        layer.traces[focus] = old.traces[focus]
        layer.contacts[focus] = Contact() if arm=="neutral" else deepcopy(old.contacts[focus])
    return removed


def changes(before,after):
    lost = grew = 0
    for a,b in zip(before,after):
        if a!=b:
            lost += ((a&15)>(b&15)) + ((a>>4)>(b>>4))
            grew += ((a&15)<(b&15)) + ((a>>4)<(b>>4))
    return dict(decreased=lost,increased=grew)


def read(c,q):
    a = c.language
    word,score,_ = a.propagate(q,c.energy)
    return dict(prediction=word,score=score,groups=a.groups(spans(q)),
                present=phrase_id(q) in a.traces,slots=len(a.traces))


def trial(seed):
    lines,questions = chain(seed)
    literals = literal_questions(lines,questions)
    c = fresh(seed)
    for line in lines:
        c.hear(line)
        c.advance(5)
    old = deepcopy(c.language)
    probes = [dict(question=q,expected=answer,literal=literal,curve=[],arms={})
              for (q,answer),literal in zip(questions,literals,strict=True)]
    peak = c.memory.peak
    with TemporaryDirectory() as td:
        before,late,idle = [Path(td)/(k+".json") for k in ("before","late","idle")]
        c.save(before)
        rest = Core83.load(before,backend="py")
        for i in range(len(UNKNOWN)+1):
            if i:
                c.hear(f"{UNKNOWN[i-1]} любит {EXAMPLES[i-1]}.")
                c.advance(5)
                rest.advance(5)
            for p in probes:
                p["curve"].append(read(c,p["question"]))
        c.save(late)
        rest.save(idle)
        for p in probes:
            q = p["question"]
            for arm in ARMS:
                source = before if arm in ("before","knockout") else idle if arm=="idle" else late
                clone = Core83.load(source,backend="py")
                removed = intervene(clone.language,old,phrase_id(q),arm)
                prompt = p["literal"] if arm=="literal" else q
                result = read(clone,prompt)
                turn = clone.hear(prompt)
                result.update(output=turn.text,removed=removed)
                p["arms"][arm] = result
                peak = max(peak,clone.memory.peak)
    return dict(seed=seed,peak=peak,probes=probes,
                masked=changes(old.context,c.language.context),
                evicted=len(old.traces.keys()-c.language.traces.keys()))


def summary(runs):
    probes = [p for r in runs for p in r["probes"]]
    def correct(p,row):
        return row["prediction"]==p["expected"]
    arms = {}
    for arm in ARMS:
        rows = [(p,p["arms"][arm]) for p in probes]
        arms[arm] = dict(predicted=sum(correct(p,r) for p,r in rows),
                         spoken=sum(r["output"]==p["expected"] for p,r in rows),
                         silent=sum(not r["output"] for p,r in rows))
    curve = [dict(step=i,present=sum(p["curve"][i]["present"] for p in probes),
                  predicted=sum(correct(p,p["curve"][i]) for p in probes))
             for i in range(len(UNKNOWN)+1)]
    return dict(total=len(probes),arms=arms,curve=curve,peak=max(r["peak"] for r in runs),
                decreased=sum(r["masked"]["decreased"] for r in runs),
                increased=sum(r["masked"]["increased"] for r in runs))


def evaluate(seeds=range(20)):
    runs = []
    for seed in seeds:
        runs.append(trial(seed))
        print("V84",seed,flush=True)
    return dict(version=84,core=83,runs=runs,summary=summary(runs))


if __name__=="__main__":
    Path("mara_v84.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),
                                     encoding="utf8")

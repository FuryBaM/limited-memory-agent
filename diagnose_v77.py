"""Transfer across held-out subjects, counterfactual facts and alternative wording."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from mara.dialogue77 import Core77
from mara.language77 import AssociativeLanguage, TOTAL, BYTES, TRACES
from mara.language76 import BYTES as LOCAL
from mara.metabolism import MetabolicConfig

NAMES = ("Барсик","Мурзик","Феликс","Тимур","Артур","Денис")
UNKNOWN = ("Зумбо","Векси","Дорн","Неон","Шуша","Кеша")
ACTIONS = ("плавать","летать","прыгать","бегать","читать","рисовать",
           "петь","танцевать","нырять","мечтать","шутить","играть")
EXAMPLES = ("считать","смотреть","спать","искать","гулять","писать")
FORMS = ("любит","умеет")
ALTERNATES = ("нравится","может")


def fresh(seed=42,**kw):
    return Core77(seed=seed,backend="py",precision="int4_sr",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def samples(seed,swap=False,reverse=False):
    rng = Random(seed+7700)
    actions = list(ACTIONS)
    rng.shuffle(actions)
    examples,facts,questions = [],[],[]
    for i,name in enumerate(("Реми","Тони","Джесси")):
        for j in range(2):
            for form in (FORMS[j],ALTERNATES[j^reverse]):
                examples.append(f"{name} {form} {EXAMPLES[2*i+j]}.")
    for i,name in enumerate(NAMES):
        for j in range(2):
            answer = actions[2*i+(j^swap)]
            facts.append(f"{name} {FORMS[j]} {answer}.")
            questions.append(dict(name=name,action=actions[2*i+(j^swap^reverse)],
                direct=f"Что {FORMS[j]} {name}?",
                transfer=f"Что {ALTERNATES[j]} {name+('у' if j==0 else '')}?",
                reordered=f"{name+('у' if j==0 else '')} что {ALTERNATES[j]}?",
                unseen=(f"Что по душе {name}у?" if j==0 else f"На что способен {name}?"),
                unknown=f"Что {ALTERNATES[j]} {UNKNOWN[i]}?"))
    rng.shuffle(examples)
    rng.shuffle(facts)
    return examples,facts,questions


def train(seed,**kw):
    examples,facts,questions = samples(seed,**kw)
    layer = AssociativeLanguage()
    for line in examples+facts:
        layer.learn(line)
    return layer,questions


def read(layer,questions):
    rows = []
    for q in questions:
        text = q["transfer"]
        rows.append(dict(**q,local=layer.complete(text)[0].strip().rstrip("."),
                    literal=layer.recall(q["direct"])[0],
                    predicted=layer.recall(text)[0],
                    reordered_result=layer.recall(q["reordered"])[0],
                    unseen_result=layer.recall(q["unseen"])[0],
                    ablated=layer.recall(text,bridge=False)[0],
                    unknown_result=layer.recall(q["unknown"])[0]))
    return rows


def dialogue_trial(seed):
    # Each question gets the same complete pre-question state of that run.
    examples,facts,items = samples(seed)
    core = fresh(seed)
    for line in examples+facts:
        core.hear(line)
    turns = []
    peak = core.memory.peak
    with TemporaryDirectory() as td:
        path = Path(td)/"trained.json"
        core.save(path)
        for item in items:
            branch = Core77.load(path,backend="py")
            before = branch.energy
            prediction = branch.language.recall(item["transfer"])[0]
            turn = branch.hear(item["transfer"])
            # Counterfactual only. The live agent and training history are untouched.
            control = Core77.load(path,backend="py")
            control.field.energy = 1.
            charged = control.hear(item["transfer"])
            peak = max(peak,branch.memory.peak,control.memory.peak)
            turns.append(dict(energy=before,prediction=prediction,charged=charged.text,
                              question=item["transfer"],expected=item["action"],
                              answer=turn.text,source=turn.source,allowed=turn.allowed))
    return dict(peak=peak,turns=turns,correct=sum(t["expected"]==t["answer"] for t in turns),
                silent=sum(not t["allowed"] for t in turns))


def trial(seed):
    layer,questions = train(seed)
    rows = read(layer,questions)
    scores = {k:mean(r[k]==r["action"] for r in rows)
              for k in ("local","literal","predicted","reordered_result","unseen_result","ablated")}
    scores["unknown_emission"] = mean(bool(r["unknown_result"]) for r in rows)
    for flag in ("swap","reverse"):
        other,items = train(seed,**{flag:True})
        changed = [other.recall(q["transfer"])[0] for q in items]
        scores[flag] = mean(r["predicted"]==r["action"] and x==q["action"]
                            and x!=r["predicted"] for x,q,r in zip(changed,items,rows))
        for r,x in zip(rows,changed):
            r[flag] = x
    return dict(seed=seed,scores=scores,nonzero=layer.nonzero(),examples=rows[:2],
                dialogue=dialogue_trial(seed))


def chat_check():
    question = "Что нравится Барсику?"
    c = fresh()
    log = []
    for text in ("Барсик любит плавать.","Реми любит нырять.","Реми нравится нырять.",
                 "Барсик умеет читать."):
        turn = c.hear(text)
        answer,confidence = c.language.recall(question)
        log.append(dict(input=text,output=turn.text,prediction=answer,confidence=confidence))
    with TemporaryDirectory() as td:
        path = Path(td)/"agent.json"
        c.save(path)
        other = Core77.load(path,backend="py")
        if other.language.recall(question)!=c.language.recall(question):
            raise AssertionError("memory changed during restore")
        turn = other.hear(question)
    return dict(history=log,question=question,answer=turn.text,source=turn.source,
                allowed=turn.allowed,peak=max(c.memory.peak,other.memory.peak))


def evaluate(seeds=range(20)):
    runs = []
    for seed in seeds:
        runs.append(trial(seed))
        if len(runs)%5==0:
            print("V77",len(runs),flush=True)
    turns = [t for r in runs for t in r["dialogue"]["turns"]]
    return dict(version=77,parameters=TOTAL,bytes=BYTES+LOCAL,traces=TRACES,
                scores={k:mean(r["scores"][k] for r in runs) for k in runs[0]["scores"]},
                dialogue=dict(total=len(turns),
                              predicted=sum(t["expected"]==t["prediction"] for t in turns),
                              charged=sum(t["expected"]==t["charged"] for t in turns),
                              correct=sum(t["expected"]==t["answer"] for t in turns),
                              silent=sum(not t["allowed"] for t in turns),
                              peak=max(r["dialogue"]["peak"] for r in runs)),
                chat=chat_check(),runs=runs)


if __name__=="__main__":
    Path("mara_v77.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),encoding="utf8")

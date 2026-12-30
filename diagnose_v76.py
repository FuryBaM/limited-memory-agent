"""Separate teacher-forced character accuracy from free continuation and core speech."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from mara.dialogue76 import Core76
from mara.language76 import Language, BYTES, CHUNKS, PARAMETERS
from mara.metabolism import MetabolicConfig

NAMES = ("Мира","Лев","Ася","Ника","Рита","Вера","Ян","Тим")
VERBS = ("плавать","читать","рисовать","гулять","петь","бегать","танцевать","летать")
NOVEL = ("молчать","смеяться","прыгать","шутить","строить","мечтать","играть","думать")


def fresh(seed=42,**kw):
    return Core76(seed=seed,backend="py",precision="int4_sr",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


def corpus(seed):
    # Two withheld verbs per name. Every name and every familiar verb occurs in training.
    order = list(VERBS)
    Random(seed).shuffle(order)
    seen,held = [],[]
    for i,name in enumerate(NAMES):
        for j,verb in enumerate(order):
            (held if (i-j)%8<2 else seen).append((name+" любит "+verb[:2],verb[2:]+"."))
    novel = [(name+" любит "+v[:2],v[2:]+".") for name,v in zip(NAMES,NOVEL)]
    blind = [(a[:-2],a[-2:]+b) for a,b in held]
    return {"seen":seen,"held":held,"blind":blind,"novel":novel}


def measure(layer,items):
    scores = [layer.score(end,start) for start,end in items]
    total = sum(x.steps for x in scores)
    outputs = [layer.complete(start)[0] for start,_ in items]
    return dict(accuracy=sum(x.hits for x in scores)/total,
                bits=sum(x.bits for x in scores)/total,
                exact=mean(x==y for x,(_,y) in zip(outputs,items)),
                empty=mean(not x for x in outputs))


def trial(seed,shuffle=False):
    layer = Language()
    data = corpus(seed)
    rng = Random(10000+seed)
    samples = [a+b for a,b in data["seen"]]
    if shuffle:
        scramble = Random(20000+seed)
        samples = ["".join(scramble.sample(x,len(x))) for x in samples]
    curve = []
    for epoch in range(6):
        if epoch:
            rng.shuffle(samples)
            for text in samples:
                layer.learn(text)
        before = layer.dump()
        curve.append({k:measure(layer,v) for k,v in data.items()})
        if layer.dump()!=before:
            raise RuntimeError("evaluation changed the model")
    examples = [dict(split=k,prefix=x,target=y,generated=layer.complete(x)[0])
                for k,items in data.items() for x,y in items[:4]]
    return dict(curve=curve,examples=examples,nonzero=layer.nonzero(),alphabet=layer.alphabet)


def coverage():
    # Synthetic capacity test, independent of language quality measurements.
    rng = Random(76)
    layer = Language()
    touched = bytearray(BYTES)
    for _ in range(192):
        layer.learn("".join(chr(0x400+rng.randrange(158)) for _ in range(256)))
        for j,b in enumerate(layer.weights):
            touched[j] |= b
    return dict(positions=sum(bool(b&15)+bool(b>>4) for b in touched),
                chunks=sum(any(touched[j:j+16]) for j in range(0,BYTES,16)),
                nonzero=layer.nonzero(),characters=192*256)


def chat_check():
    c = fresh()
    log = []
    for text in ["Тебя зовут Мара."]*3+["Тебя зовут"]:
        turn = c.hear(text)
        log.append(dict(input=text,output=turn.text,source=turn.source,allowed=turn.allowed))
    with TemporaryDirectory() as td:
        p = Path(td)/"state.json"
        c.save(p)
        restored = Core76.load(p,backend="py")
        if c.language.dump()!=restored.language.dump():
            raise AssertionError("character snapshot mismatch")
    return dict(turns=log,peak=c.memory.peak,restored=True)


def evaluate(seeds=range(10)):
    seeds = list(seeds)
    groups = {}
    for mode in ("natural","shuffled"):
        runs = [trial(seed,mode=="shuffled") for seed in seeds]
        groups[mode] = dict(curves={split:{key:[mean(r["curve"][i][split][key] for r in runs)
                       for i in range(6)] for key in ("accuracy","bits","exact","empty")}
                       for split in ("seen","held","blind","novel")},
                       examples=runs[0]["examples"],nonzero=mean(r["nonzero"] for r in runs))
    return dict(version=76,seeds=seeds,parameters=PARAMETERS,chunks=CHUNKS,bytes=BYTES,
                groups=groups,coverage=coverage(),chat=chat_check())


if __name__=="__main__":
    Path("mara_v76.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),encoding="utf8")

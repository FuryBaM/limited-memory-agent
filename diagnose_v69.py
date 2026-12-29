"""Predefined development grid and untouched paired transfer trials."""
import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, stdev

from diagnose_v65 import Chunks64, LOSS, MetabolicConfig, select, NAMES, available, status
from diagnose_v68 import fresh as previous
from mara.dialogue69 import Core69, Laws


@dataclass(frozen=True)
class World:
    lengths: tuple
    period: int
    noise: float
    slip: float
    price: float
    starts: float = .25


DEV = {"quiet":World((2,2,2),40,0.,0.,.0006),
       "noise":World((2,2,2),40,.3,.18,.0006),
       "cost":World((2,2,2),40,.3,.18,.02)}
TEST = {"long":World((3,3),50,.22,.12,.001),
        "unequal":World((1,3,2),50,.32,.2,.0008,.15),
        "costly":World((3,2,2),50,.4,.24,.009,.1)}
GRID = tuple(Laws(*v) for v in product((.45,.9),(.12,.32),(.02,.10),(.02,.06)))


def fresh(seed=42,precision="int4_sr",**kw):
    return Core69(seed=seed,backend="py",precision=precision,
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


class Paths:
    """Only the simulator receives route lengths, timing and outcomes."""
    def __init__(self,seed,world):
        self.world = world
        self.rng = rng = Random(69000+seed)
        codes = rng.sample(range(8),1+sum(world.lengths))
        self.root = codes.pop()
        self.paths = [[codes.pop() for _ in range(n)] for n in world.lengths]
        self.keys = rng.sample(range(8),len(self.paths))
        self.go = rng.randrange(8)
        self.stage = None
        self.episode = -1

    def reset(self):
        if self.stage is not None:
            raise RuntimeError("episode incomplete")
        self.episode += 1
        short,route,self.slip,self.side = [self.rng.random() for _ in range(4)]
        self.route = int(route*len(self.paths))
        self.stage = len(self.paths[self.route]) if short<self.world.starts else 0
        return self.observe()

    def observe(self):
        if self.stage is None:
            return None
        if self.stage==0:
            return self.root,tuple(sorted(self.keys))
        return self.paths[self.route][self.stage-1],(self.go,)

    def step(self,action):
        if self.stage is None or action not in self.observe()[1]:
            raise ValueError("unavailable action")
        good = bad = 0.
        if self.stage==0:
            self.route = self.keys.index(action)
            if self.slip<self.world.slip:
                n = len(self.paths)
                self.route = (self.route+1+int(self.side*(n-1)))%n
        if self.stage==len(self.paths[self.route]):
            best = (self.episode//self.world.period)%2
            if self.route==2:
                good = .25
            elif self.route==best:
                good = 1.
            else:
                bad = 1.
            self.stage = None
        else:
            self.stage += 1
        return self.observe(),good,bad


def average(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}


def trial(laws,seed,w):
    opts = dict(price=w.price,mode="off")
    c = previous(seed,**opts) if laws is None else fresh(seed,laws=laws,**opts)
    env = Paths(seed,w)
    noise = Chunks64(seed,mode="seeded",amplitude=w.noise,stream="actions").decay(
        3*w.period,capture=True)
    rows = []
    for i in range(3*w.period):
        obs = env.reset()
        root = env.stage==0
        first = None
        while obs:
            d = c.choose(*obs,drive=noise[8*i:8*i+8])
            first = first or d
            obs,g,h = env.step(d.action)
            c.settle(obs[0] if obs else None,g,h)
            c.advance(.1)
        if root:
            rows.append((i,dict(net=g-LOSS*h-first.cost,harm=h,cost=first.cost,
                                energy=c.energy,depth=first.depth,second=float(first.depth>=2),
                                eta=getattr(c,"eta",.22))))
        if i+1==w.period:
            # Read-only evaluator copies. No replay or feedback to the agent.
            records = dict(c.experience)
            old = {k:(r.benefit,r.harm) for k,r in records.items()
                   if k[0] in {path[-1] for path in env.paths[:2]}}
        if i+1==2*w.period:
            survivors = sum(c.experience.get(k) is r for k,r in records.items())
            kept = sum(k in c.experience and pair==(c.experience[k].benefit,c.experience[k].harm)
                       for k,pair in old.items())
            recall = []
        if i+1 in (2*w.period,2*w.period+10,3*w.period):
            # A missing prediction receives the maximum two-channel MSE.
            distances = [((c.experience[k].benefit-g)**2+(c.experience[k].harm-h)**2)/2
                         if k in c.experience else 1. for k,(g,h) in old.items()]
            recall.append(sum(distances))
    phases = [average([r for i,r in rows if i//w.period==p]) for p in range(3)]
    early = average([r for i,r in rows if i>=w.period and i%w.period<10])
    return dict(seed=seed,avg=average([r for _,r in rows]),phases=phases,early=early,
                kept=kept,original=len(old),peak=c.memory.peak,recall=recall,
                survivors=survivors,records=len(records))


def summarize(laws,seeds,w):
    trials = [trial(laws,s,w) for s in seeds]
    count = sum(t["original"] for t in trials)
    return dict(avg=average([t["avg"] for t in trials]),early=average([t["early"] for t in trials]),
                phases=[average([t["phases"][i] for t in trials]) for i in range(3)],
                retention=sum(t["kept"] for t in trials)/count if count else None,
                survival=sum(t["survivors"] for t in trials)/sum(t["records"] for t in trials),
                recall_mse=[sum(t["recall"][i] for t in trials)/count if count else None
                            for i in range(3)],
                peak=max(t["peak"] for t in trials),
                scores=[t["avg"]["net"] for t in trials])


def tune(seeds,grid=GRID):
    rows = []
    for laws in grid:
        scores = {name:summarize(laws,seeds,w)["avg"]["net"] for name,w in DEV.items()}
        rows.append(dict(laws=asdict(laws),scores=scores,score=mean(scores.values())))
    return sorted(rows,key=lambda row:row["score"],reverse=True)


def paired(a,b):
    delta = [x-y for x,y in zip(a,b)]
    return dict(delta=mean(delta),wins=sum(x>1e-9 for x in delta),
                losses=sum(x< -1e-9 for x in delta),se=stdev(delta)/len(delta)**.5)


def evaluate(dev=range(6),test=range(100,140),grid=GRID):
    dev,test = list(dev),list(test)
    if not dev or len(test)<2 or len(set(dev+test))!=len(dev)+len(test):
        raise ValueError("need disjoint, unique development and test seeds")
    print("Подбор",len(grid),"вариантов",flush=True)
    ranking = tune(dev,grid)
    best = Laws(**ranking[0]["laws"])
    print("Выбрано",best,flush=True)
    policies = dict(v68=None,base=replace(best,trace=0.,meta=0.),trace=replace(best,meta=0.),
                    meta=replace(best,trace=0.),full=best)
    results = {}
    for name,w in TEST.items():
        print(name,len(test),flush=True)
        runs = results[name] = {k:summarize(v,test,w) for k,v in policies.items()}
        runs["full"]["paired"] = {k:paired(runs["full"]["scores"],v["scores"])
                                  for k,v in runs.items() if k!="full"}
    return dict(version=69,selected=NAMES[select("auto")],dev=dev,test=test,ranking=ranking,
                settings={k:asdict(w) for k,w in {**DEV,**TEST}.items()},scenarios=results)


if __name__=="__main__":
    Path("mara_v69.json").write_text(json.dumps(evaluate(),allow_nan=False),encoding="utf8")

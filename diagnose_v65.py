"""Paired delayed-outcome experiments. Only the environment knows the routes."""
import json
from pathlib import Path
from random import Random
from statistics import mean

from diagnose_v64 import select, available, NAMES, status, MetabolicConfig
from mara.dialogue64 import Chunks64
from mara.dialogue65 import Core65, POLICIES, PRICE, LOSS

SCENARIOS = {"quiet":(0.,0.),"internal":(.3,0.),"slip":(0.,.18),"both":(.3,.18)}


def fresh(seed=42,precision="int4_sr",**kw):
    return Core65(seed=seed,precision=precision,backend="py",
                  metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045),**kw)


class Routes:
    """Three paths. Route identities and observation codes vary across seeds."""
    def __init__(self,seed,period=60,slip=0.,starts=True):
        rng = Random(65000+seed)
        self.codes = rng.sample(range(8),7)
        self.keys = rng.sample(range(8),3)
        self.go = rng.randrange(8)
        self.period,self.slip,self.starts = period,slip,starts
        self.rng = rng
        self.episode = -1
        self.stage = 3

    def reset(self):
        if self.stage!=3:
            raise RuntimeError("previous episode is incomplete")
        self.episode += 1
        # Draw the same disturbances regardless of action.
        start,route,self.u,self.side = [self.rng.random() for _ in range(4)]
        self.stage = 2 if self.starts and start<.25 else 0
        self.route = int(3*route)
        return self.observe()

    def observe(self):
        if self.stage==3:
            return None
        if not self.stage:
            return self.codes[0],tuple(sorted(self.keys))
        return self.codes[1+self.route*2+self.stage-1],(self.go,)

    def step(self,action):
        if self.stage==3 or action not in self.observe()[1]:
            raise ValueError("unavailable action")
        good,bad = 0.,0.
        if self.stage==0:
            self.route = self.keys.index(action)
            if self.u<self.slip:
                self.route = (self.route+1+int(self.side>=.5))%3
        elif self.stage==2:
            best = (self.episode//self.period)%2
            if self.route==2:
                good = .25
            elif self.route==best:
                good = 1.
            else:
                bad = 1.
        self.stage += 1
        return self.observe(),good,bad


def series(policy,seed,period=60,amplitude=0.,slip=0.,starts=True,price=PRICE):
    core = fresh(seed,policy=policy,price=price,mode="off")
    env = Routes(seed,period,slip,starts)
    # Precompute a common independent drive. No imagined action draws extra noise.
    drive = Chunks64(seed,mode="seeded",amplitude=amplitude,stream="actions")
    noise = drive.decay(3*period,capture=True)
    rows = []
    for i in range(3*period):
        obs = env.reset()
        root = env.stage==0
        first = None
        error = []
        while obs is not None:
            state,actions = obs
            decision = core.choose(state,actions,drive=noise[8*i:8*i+8])
            first = first or decision
            obs,g,h = env.step(decision.action)
            error.append(core.settle(None if obs is None else obs[0],g,h))
            core.advance(.1)
        if root:
            rows.append(dict(episode=i,benefit=g,harm=h,net=g-LOSS*h-first.cost,
                             depth=first.depth,work=first.work,cost=first.cost,
                             error=mean(error),confidence=first.confidence,energy=core.energy))
    return rows,core.memory.peak


def summarize(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0] if k!="episode"}


def experiment(seeds,period,amplitude,slip,starts=True,price=PRICE):
    runs = {}
    for policy in POLICIES:
        trials = []
        buckets = [[] for _ in range(18)]
        for seed in seeds:
            rows,peak = series(policy,seed,period,amplitude,slip,starts,price)
            for r in rows:
                buckets[6*r["episode"]//period].append(r)
            by_phase = [summarize([r for r in rows if r["episode"]//period==i])
                        for i in range(3)]
            early = [r for r in rows if r["episode"]>=period and r["episode"]%period<period//4]
            trials.append(dict(seed=seed,peak=peak,all=summarize(rows),early=summarize(early),
                               phases=by_phase,choices=len(rows)))
        runs[policy] = dict(trials=trials,curve=[summarize(b) for b in buckets],
                            avg=summarize([t["all"] for t in trials]),
                            early=summarize([t["early"] for t in trials]),
                            peak=max(t["peak"] for t in trials))
    for policy,r in runs.items():
        r["paired"] = {}
        for ref in ("reactive","one","plan"):
            delta = [a["all"]["net"]-b["all"]["net"]
                     for a,b in zip(r["trials"],runs[ref]["trials"])]
            r["paired"][ref] = dict(delta=mean(delta),wins=sum(d>1e-9 for d in delta),
                                    losses=sum(d< -1e-9 for d in delta))
    return runs


def evaluate(seeds=range(40),period=60):
    seeds = list(seeds)
    results = {}
    for name,(amp,slip) in SCENARIOS.items():
        print(name,len(seeds),"сидов",flush=True)
        results[name] = experiment(seeds,period,amp,slip)
    print("Контроль без коротких стартов",flush=True)
    control = experiment(seeds,period,.3,.18,starts=False)
    return dict(version=65,selected=NAMES[select("auto")],price=PRICE,loss=LOSS,
                seeds=seeds,period=period,settings=SCENARIOS,scenarios=results,control=control)


if __name__=="__main__":
    Path("mara_v65.json").write_text(json.dumps(evaluate(),ensure_ascii=False,allow_nan=False),encoding="utf8")

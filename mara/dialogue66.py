"""Online selection of computation budgets using delayed, external returns."""
from dataclasses import dataclass, asdict
from math import exp, sqrt
from random import Random

from .dialogue65 import Core65, GAMMA, MAX_WORK, MAX_DEPTH, utility, stream_seed
from .homeostasis import clip

DEPTH = 5
# Per-depth estimates, candidate scores, extra stack frames, trace and diagnostics.
RESERVE = 2*(DEPTH+1) + DEPTH-MAX_DEPTH + 2
BOUND = 1/(1-GAMMA)


@dataclass
class Estimate:
    visits: int = 0
    benefit: float = 0.
    harm: float = 0.
    work: float = 0.

    def update(self,good,bad,work,plasticity):
        self.visits += 1
        rate = max(1/self.visits,clip(.06*plasticity))
        self.benefit += rate*(good-self.benefit)
        self.harm += rate*(bad-self.harm)
        self.work += rate*(work-self.work)

    def check(self):
        if type(self.visits)!=int or self.visits<0:
            raise ValueError("invalid samples")
        for value,limit in ((self.benefit,BOUND),(self.harm,BOUND),(self.work,MAX_WORK)):
            if type(value) not in (int,float) or not 0<=value<=limit+1e-7:
                raise ValueError("invalid depth estimate")


@dataclass
class Trace:
    depth: int
    work: int
    discount: float = 1.
    good: float = 0.
    bad: float = 0.


class Core66(Core65):
    def __init__(self,*args,learn_depth=True,**kw):
        super().__init__(*args,policy="plan",**kw)
        if type(learn_depth)!=bool or not self.memory.room(RESERVE,optional=True):
            raise ValueError("invalid depth settings or insufficient memory")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.learn_depth = learn_depth
        self.estimates = [Estimate() for _ in range(DEPTH+1)]
        self.trace = None
        self.regulation = {}
        self.expected = (0.,0.)

    @property
    def locked(self):
        return self.field.frozen or self.field.plastic_frozen or self.associative.frozen

    def _depth_value(self,depth,r):
        return utility((r.benefit,r.harm))

    def _prepare_context(self,records,familiarity):
        pass

    def distribution(self,width,familiarity):
        """Softmax over total horizons. Continuing buys all intermediate passes."""
        c = self.chemistry
        temp = .065 + .13*c.noradrenaline + .065*(1-familiarity)
        price = self.price*c.effort*(1+.65*familiarity)/(self.energy+.05)
        scores = []
        for depth,r in enumerate(self.estimates):
            n = r.visits
            prior = min(MAX_WORK,width*depth*(depth+1)/2)
            work = (n*r.work+prior)/(n+1)
            value = self._depth_value(depth,r)*n/(n+3)
            uncertainty = .45/sqrt(n+1)
            scores.append(value+uncertainty-price*work)
        best = max(scores)
        weights = [exp((s-best)/temp) for s in scores]
        total = sum(weights)
        return tuple(w/total for w in weights)

    def _search_parameters(self,actions,records,conf,noise):
        if len(actions)==1:
            return 0,noise,0.
        self._finish()
        c = self.chemistry
        familiarity = sum(r.visits/(r.visits+3) for r in records if r)/len(actions)
        gain = clip(.45+.65*(1-familiarity)+1.4*c.noradrenaline+.35*abs(c.dopamine),0.,2.)
        epsilon = clip(.025+.07*gain)
        self._prepare_context(records,familiarity)
        horizon,probs = self._budget(len(actions),familiarity)
        self.regulation = dict(probabilities=probs,familiarity=familiarity,gain=gain,
                               exploration=epsilon,requested=horizon)
        return horizon,tuple(clip(x*gain,-1.) for x in noise),epsilon

    def _budget(self,width,familiarity):
        probs = self.distribution(width,familiarity)
        u = Random(stream_seed(self.field.seed,("depth",self.decisions))).random()
        horizon = 0
        while horizon<DEPTH and u>=probs[horizon]:
            u -= probs[horizon]
            horizon += 1
        return horizon,probs

    def _finish(self):
        t = self.trace
        if t and self.learn_depth and not self.locked:
            self.estimates[t.depth].update(t.good,t.bad,t.work,self.chemistry.plasticity)
        self.trace = None

    def choose(self,state,actions,*,drive=None):
        actions = tuple(actions)
        d = super().choose(state,actions,drive=drive)
        self.expected = d.prediction[1:] if d.prediction else (0.,0.)
        if len(actions)>1:
            # Credit ends at the next genuine choice. Forced actions extend the trace.
            if d.work or (d.confidence and not self.regulation["requested"]):
                self.trace = Trace(d.depth,d.work)
        return d

    def settle(self,next_state,benefit,harm):
        error = super().settle(next_state,benefit,harm)
        self.chemistry.observe(error,self.energy)
        self.chemistry.outcome(benefit,harm,*self.expected)
        t = self.trace
        if t:
            t.good += t.discount*benefit
            t.bad += t.discount*harm
            t.discount *= GAMMA
        if next_state is None:
            self._finish()
        return error

    def dump_internal(self):
        return dict(version=66,base=super().dump_internal(),learn_depth=self.learn_depth,
                    estimates=[asdict(r) for r in self.estimates])

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=66:
            super().restore_internal(data)
            self.policy = "plan"
            return
        if (set(data)!={"version","base","learn_depth","estimates"}
                or type(data["learn_depth"])!=bool or type(data["base"])!=dict
                or data["base"].get("version")!=65 or data["base"].get("policy")!="plan"
                or type(data["estimates"])!=list or len(data["estimates"])!=DEPTH+1):
            raise ValueError("invalid V66 snapshot")
        super().restore_internal(data["base"])
        for i,row in enumerate(data["estimates"]):
            if type(row)!=dict or set(row)!=set(asdict(Estimate())):
                raise ValueError("invalid depth record")
            self.estimates[i] = Estimate(**row)
            self.estimates[i].check()
        self.learn_depth = data["learn_depth"]

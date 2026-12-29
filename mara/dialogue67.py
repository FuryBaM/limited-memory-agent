"""Context-dependent value of computation. Only real returns train the rows."""
from math import sqrt
from .contracts import unit
from .dialogue65 import utility
from .dialogue66 import Core66, DEPTH, BOUND
from .homeostasis import clip

FEATURES = ("bias","familiarity","surprise","change","conflict","energy",
            "dopamine","noradrenaline","adenosine","previous_cost")
RESERVE = 2*(DEPTH+1)+3  # two rows per depth, decision context, history, scratch


def dot(w,x):
    return sum(a*b for a,b in zip(w,x))


def adapt(w,x,target,rate):
    error = target-dot(w,x)
    for j,a in enumerate(x):
        w[j] = clip(w[j]+rate*error*a,-BOUND,BOUND)


class Core67(Core66):
    def __init__(self,*args,contextual=True,**kw):
        super().__init__(*args,**kw)
        if type(contextual)!=bool or not self.memory.room(RESERVE,optional=True):
            raise ValueError("invalid context settings or insufficient memory")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.contextual = contextual
        self.weights = [[[0.]*len(FEATURES) for _ in range(2)] for _ in range(DEPTH+1)]
        self.context = (1.,)+(0.,)*(len(FEATURES)-1)
        self.previous_cost = 0.
        self.surprise = 0.
        self.previous_surprise = 0.

    def _prepare_context(self,records,familiarity):
        c = self.chemistry
        scores = sorted((utility((r.q_good,r.q_bad)) if r else 0. for r in records),
                        reverse=True)
        conflict = 1/(1+scores[0]-scores[1])
        x = (1.,familiarity-.5,self.surprise,self.surprise-self.previous_surprise,
             conflict-.5,self.energy-.5,c.dopamine,c.noradrenaline,c.adenosine,
             self.previous_cost/(self.previous_cost+.02))
        # The constant-input control has the same norm and update rule.
        if self.contextual:
            norm = sqrt(dot(x,x))
            self.context = tuple(v/norm for v in x)

    def _depth_value(self,depth,r):
        return utility(tuple(clip(dot(w,self.context),0.,BOUND) for w in self.weights[depth]))

    def _finish(self):
        t = self.trace
        if t and self.learn_depth and not self.locked:
            rate = clip(.22*self.chemistry.plasticity)
            for w,target in zip(self.weights[t.depth],(t.good,t.bad)):
                adapt(w,self.context,target,rate)
        super()._finish()

    def choose(self,state,actions,*,drive=None):
        actions = tuple(actions)
        d = super().choose(state,actions,drive=drive)
        if len(actions)>1:
            self.previous_cost = d.cost
        return d

    def settle(self,next_state,benefit,harm):
        error = super().settle(next_state,benefit,harm)
        self.previous_surprise,self.surprise = self.surprise,error
        return error

    def dump_internal(self):
        return dict(version=67,base=super().dump_internal(),contextual=self.contextual,
                    weights=[[w.copy() for w in pair] for pair in self.weights],
                    history=[self.previous_cost,self.surprise,self.previous_surprise])

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=67:
            super().restore_internal(data)
            for pair,r in zip(self.weights,self.estimates):
                pair[0][0],pair[1][0] = r.benefit,r.harm
            return
        if (set(data)!={"version","base","contextual","weights","history"}
                or type(data["contextual"])!=bool or type(data["base"])!=dict
                or data["base"].get("version")!=66 or type(data["weights"])!=list
                or len(data["weights"])!=DEPTH+1 or type(data["history"])!=list
                or len(data["history"])!=3):
            raise ValueError("invalid V67 snapshot")
        for value in data["history"]:
            unit(value)
        for pair in data["weights"]:
            if type(pair)!=list or len(pair)!=2:
                raise ValueError("invalid context rows")
            for row in pair:
                if (type(row)!=list or len(row)!=len(FEATURES)
                        or any(type(v) not in (float,int) or not -BOUND<=v<=BOUND for v in row)):
                    raise ValueError("invalid context weights")
        super().restore_internal(data["base"])
        self.weights = [[w.copy() for w in pair] for pair in data["weights"]]
        self.contextual = data["contextual"]
        self.previous_cost,self.surprise,self.previous_surprise = data["history"]

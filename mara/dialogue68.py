"""Learn marginal forecast improvement from completed, paid search passes."""
from math import exp, log, sqrt
from random import Random

from .dialogue65 import stream_seed, utility
from .dialogue66 import BOUND, DEPTH
from .dialogue67 import Core67, FEATURES, adapt, dot
from .homeostasis import clip

INPUTS = FEATURES + ("belief_change","entropy_drop","remaining_energy","price")
# All alternatives until actual choice, pass features, weights, diagnostics, scratch.
RESERVE = 8*(DEPTH+1) + 4*DEPTH + 3


def loss(pair,target):
    return sum((a-b)**2 for a,b in zip(pair,target))/2


def entropy(values):
    """Normalized entropy of the softmax over model utilities, before exploration."""
    scores = [utility(v) for v in values]
    peak = max(scores)
    weights = [exp(s-peak) for s in scores]
    total = sum(weights)
    return -sum(w/total*log(w/total) for w in weights)/log(len(weights))


def probability(w,x,temperature):
    return 1/(1+exp(-clip(dot(w,x)/temperature,-40.,40.)))


class Core68(Core67):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        if not self.memory.room(RESERVE,optional=True):
            raise ValueError("insufficient memory for pass history")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.margins = [[0.]*len(INPUTS) for _ in range(DEPTH)]
        self.passes = []
        self.inputs = []
        self.feedback = []
        self.selected = None

    def _budget(self,width,familiarity):
        self.passes = []
        self.inputs = []
        self.feedback = []
        self.selected = None
        return DEPTH,[]

    def _record_pass(self,values,work):
        change = drop = 0.
        if self.passes:
            prev = self.passes[-1][0]
            change = sqrt(sum(loss(a,b) for a,b in zip(prev,values))/len(values))
            drop = entropy(prev)-entropy(values)
        self.passes.append((tuple(values),work,change,drop))

    def _temperature(self):
        return .04+.08*self.chemistry.noradrenaline

    def _levels(self,horizon):
        rng = Random(stream_seed(self.field.seed,("continue",self.decisions)))
        for i in range(horizon):
            _,work,change,drop = self.passes[-1]
            x = self.context+(change,drop,self.energy-self.price*work,
                              self.price/(self.price+.01))
            norm = sqrt(dot(x,x))
            x = tuple(v/norm for v in x)
            p = probability(self.margins[i],x,self._temperature())
            self.regulation["probabilities"].append(p)
            # Bernoulli sampling, no cut-off on any internal signal.
            if not rng.choices((False,True),(1-p,p))[0]:
                return
            self.inputs.append(x)
            yield i+1

    def choose(self,state,actions,*,drive=None):
        actions = tuple(actions)
        d = super().choose(state,actions,drive=drive)
        if len(actions)>1:
            self.pass_price = self.price
            self.selected = actions.index(d.action)
        return d

    def _finish(self):
        # A new branching choice censors the previous return. Only score
        # terminal trajectories, whose full discounted outcome is known.
        self.trace = None

    def settle(self,next_state,benefit,harm):
        trace = self.trace
        error = super().settle(next_state,benefit,harm)
        if next_state is None and trace is not None:
            self._score((trace.good,trace.bad))
        return error

    def _score(self,target):
        for i,(before,after) in enumerate(zip(self.passes,self.passes[1:])):
            old = loss(before[0][self.selected],target)
            new = loss(after[0][self.selected],target)
            cost = self.pass_price*(after[1]-before[1])
            reward = old-new-cost
            self.feedback.append(dict(level=i+1,old=old,new=new,cost=cost,reward=reward,
                                      change=after[2],entropy_drop=after[3]))
        if self.learn_depth and not self.locked:
            self._learn_passes()

    def _learn_passes(self):
        rate = clip(.22*self.chemistry.plasticity)
        for i,item in enumerate(self.feedback):
            adapt(self.margins[i],self.inputs[i],item["reward"],rate)

    def dump_internal(self):
        return dict(version=68,base=super().dump_internal(),
                    margins=[row.copy() for row in self.margins])

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=68:
            return super().restore_internal(data)
        if (set(data)!={"version","base","margins"} or type(data["base"])!=dict
                or data["base"].get("version")!=67 or type(data["margins"])!=list
                or len(data["margins"])!=DEPTH):
            raise ValueError("invalid V68 snapshot")
        for row in data["margins"]:
            if (type(row)!=list or len(row)!=len(INPUTS)
                    or any(type(v) not in (float,int) or not -BOUND<=v<=BOUND for v in row)):
                raise ValueError("invalid marginal weights")
        super().restore_internal(data["base"])
        self.margins = [row.copy() for row in data["margins"]]

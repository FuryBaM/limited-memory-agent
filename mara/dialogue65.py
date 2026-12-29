"""Bounded action-conditioned predictions over anonymous observations."""
from dataclasses import dataclass, field, asdict
from random import Random

from .contracts import unit
from .dialogue64 import Core64, stream_seed

POLICIES = ("reactive", "one", "plan", "adaptive")
GAMMA = .91
LOSS = 1.25
MAX_DEPTH = 3
MAX_WORK = 64
PRICE = .0006
# Eight root alternatives, one frame per depth, one pending real decision.
WORKSPACE = 8 + MAX_DEPTH + 1


def code(x):
    if type(x)!=int or not 0<=x<8:
        raise ValueError("expected an integer channel from 0 to 7")
    return x


def utility(pair):
    return pair[0]-LOSS*pair[1]


@dataclass(slots=True)
class Experience:
    # Eight possible successor channels and one terminal outcome.
    probabilities: list = field(default_factory=lambda: [0.]*9)
    benefit: float = 0.
    harm: float = 0.
    q_good: float = 0.
    q_bad: float = 0.
    error: float = 0.
    visits: int = 0

    def confidence(self):
        return self.visits/(self.visits+2)*(1-self.error)

    def check(self):
        if (type(self.visits)!=int or self.visits<1 or type(self.probabilities)!=list
                or len(self.probabilities)!=9):
            raise ValueError("invalid experience")
        for x in (*self.probabilities,self.benefit,self.harm,self.error):
            unit(x)
        if abs(sum(self.probabilities)-1)>1e-6:
            raise ValueError("invalid distribution")
        for x in (self.q_good,self.q_bad):
            if type(x) not in (int,float) or not 0<=x<=1/(1-GAMMA)+1e-6:
                raise ValueError("invalid discounted outcome")


@dataclass(frozen=True)
class Decision:
    action: int
    depth: int
    work: int
    cost: float
    confidence: float
    values: tuple
    prediction: tuple | None


class Exhausted(Exception):
    pass


class Core65(Core64):
    def __init__(self,*args,policy="adaptive",price=PRICE,**kw):
        super().__init__(*args,**kw)
        if policy not in POLICIES:
            raise ValueError("unknown policy")
        unit(price)
        self.policy,self.price = policy,price
        self.experience = {}
        self.pending_action = None
        self.decisions = 0

    def _best(self,state):
        return max(((r.q_good,r.q_bad) for (s,a),r in self.experience.items() if s==state),
                   key=utility,default=(0.,0.))

    def _roll(self,state,action,depth,work,limit):
        r = self.experience.get((state,action))
        if r is None:
            return (0.,0.)
        if not depth:
            return (r.q_good,r.q_bad)
        if work[0]>=limit:
            raise Exhausted
        work[0]+=1
        good,bad = r.benefit,r.harm
        for nxt,p in enumerate(r.probabilities[:8]):
            if not p:
                continue
            if depth==1:
                future = self._best(nxt)
            else:
                future = max((self._roll(s,a,depth-1,work,limit)
                              for s,a in self.experience if s==nxt),
                             key=utility,default=(0.,0.))
            good += GAMMA*p*future[0]
            bad += GAMMA*p*future[1]
        return good,bad

    def _search_parameters(self,actions,records,conf,noise):
        return {"reactive":0,"one":1,"plan":MAX_DEPTH,"adaptive":MAX_DEPTH}[self.policy],noise,.08

    def _levels(self,horizon):
        return range(1,horizon+1)

    def _record_pass(self,values,work):
        pass

    def choose(self,state,actions,*,drive=None):
        """Reserve one real action. Drive is optional additive noise, never supervision."""
        if self.pending_action is not None:
            raise RuntimeError("an outcome is still pending")
        state = code(state)
        actions = tuple(code(a) for a in actions)
        if not actions or len(set(actions))!=len(actions):
            raise ValueError("expected distinct available actions")
        noise = (0.,)*8 if drive is None else tuple(drive)
        if len(noise)!=8 or any(type(x) not in (int,float) or not -1<=x<=1 for x in noise):
            raise ValueError("invalid drive")
        m = self.memory
        if not m.room(WORKSPACE,optional=True):
            raise RuntimeError("no room for an action")
        m.scratch += WORKSPACE
        m.check()
        try:
            rng = Random(stream_seed(self.field.seed,self.decisions))
            explore,choice,stop = rng.random(),rng.random(),rng.random()
            records = [self.experience.get((state,a)) for a in actions]
            conf = sum(r.confidence() for r in records if r)/len(actions)
            work = [0]
            limit = MAX_WORK if self.price*MAX_WORK<=self.energy else int(self.energy/self.price)
            values = [self._roll(state,a,0,work,limit) for a in actions]
            depth = 0
            horizon,noise,epsilon = self._search_parameters(actions,records,conf,noise)
            if len(actions)>1 and any(records):
                self._record_pass(values,0)
                for level in self._levels(horizon):
                    if self.policy=="adaptive" and level>1:
                        # A small gap leaves more opportunity to change the action.
                        first,second = sorted(map(utility,values),reverse=True)[:2]
                        gain = conf*GAMMA**level/(1+abs(first-second))
                        expense = self.price*max(len(actions),work[0])/(self.energy+.001)
                        if stop >= gain/(gain+expense+.015):
                            break
                        stop = rng.random()
                    try:
                        proposal = [self._roll(state,a,level,work,limit) for a in actions]
                    except Exhausted:
                        break  # Charge the partial pass, never compare unequal depths.
                    values,depth = proposal,level
                    self._record_pass(values,work[0])
            # Keep exploration and sensory perturbations paired across controllers.
            scores = [utility(v)+noise[a]+.22/(1+(r.visits if r else 0))**.5
                      for a,v,r in zip(actions,values,records)]
            if explore < epsilon:
                idx = int(choice*len(actions))
            else:
                ties = [j for j,x in enumerate(scores) if x==max(scores)]
                idx = ties[int(choice*len(ties))]
            cost = self.price*work[0]
            self.field.energy = max(0.,self.energy-cost)
            if cost:
                self.chemistry.exert(cost)
            self.pending_action = state,actions[idx]
            self.decisions += 1
            r = records[idx]
            forecast = (tuple(r.probabilities),r.benefit,r.harm) if r else None
            return Decision(actions[idx],depth,work[0],cost,conf,tuple(zip(actions,values)),forecast)
        finally:
            m.scratch -= WORKSPACE
            if self.pending_action is not None:
                m.context_slots += 1
            m.check()

    def settle(self,next_state,benefit,harm):
        """Only this external observation can update the world model."""
        if self.pending_action is None:
            raise RuntimeError("no real action pending")
        nxt = 8 if next_state is None else code(next_state)
        unit(benefit)
        unit(harm)
        key = self.pending_action
        r = self.experience.get(key)
        if r is None:
            r = Experience()
        p = r.probabilities[nxt]
        error = (1-p+abs(benefit-r.benefit)+abs(harm-r.harm))/3
        future = self._best(nxt)
        self.pending_action = None
        self.memory.context_slots -= 1
        if self.field.frozen or self.field.plastic_frozen or self.associative.frozen:
            return error
        if not r.visits:
            if not self.memory.room(WORKSPACE+1,optional=True):
                if not self.experience:
                    return error
                victim = min(self.experience,key=lambda k:self.experience[k].confidence())
                del self.experience[victim]
                self.memory.context_slots -= 1
            self.experience[key] = r
            self.memory.context_slots += 1
            self.memory.check()
        alpha = .28+.55*error if r.visits else 1.
        for j,v in enumerate(r.probabilities):
            r.probabilities[j] += alpha*((j==nxt)-v)
        r.benefit += alpha*(benefit-r.benefit)
        r.harm += alpha*(harm-r.harm)
        r.q_good += alpha*(benefit+GAMMA*future[0]-r.q_good)
        r.q_bad += alpha*(harm+GAMMA*future[1]-r.q_bad)
        r.error += .25*(error-r.error)
        r.visits += 1
        return error

    def dump_internal(self):
        return dict(version=65,base=super().dump_internal(),policy=self.policy,price=self.price,
                    decisions=self.decisions,records=[[s,a,asdict(r)] for (s,a),r in self.experience.items()])

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=65:
            return super().restore_internal(data)
        if (set(data)!={"version","base","policy","price","decisions","records"}
                or type(data["base"])!=dict or data["base"].get("version")!=64
                or data["policy"] not in POLICIES or type(data["records"])!=list
                or type(data["decisions"])!=int or data["decisions"]<0):
            raise ValueError("invalid V65 snapshot")
        super().restore_internal(data["base"])
        unit(data["price"])
        self.policy,self.price,self.decisions = data["policy"],data["price"],data["decisions"]
        if not self.memory.room(len(data["records"]),optional=True):
            raise ValueError("world memory exceeds budget")
        for row in data["records"]:
            if type(row)!=list or len(row)!=3 or type(row[2])!=dict or row[2].keys()!=set(Experience.__slots__):
                raise ValueError("invalid record")
            key = code(row[0]),code(row[1])
            if key in self.experience:
                raise ValueError("duplicate experience")
            record = Experience(**row[2])
            record.check()
            self.experience[key] = record
            self.memory.context_slots += 1
        self.memory.check()

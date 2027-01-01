"""Project externally confirmed V63 associations back into V91 working weights."""
import ctypes as C
from math import dist
from .curiosity91 import Learner,N
from .dialogue62 import Links,check
from .dialogue63 import Evidence,Q,native63


class Bank:
    """Four source nodes and four destinations. Pair boundaries reset traces."""
    def __init__(self,seed):
        self.links = Links(rng=seed)
        self.evidence = Evidence()

    def pair(self,x,y,gain):
        self.links.trace[:] = (0.,)*8
        lib = native63()
        for winner in (x,4+y):
            check(lib.mara_links63_observe(self.links,self.evidence,winner,gain))

    def age(self,depth):
        check(native63().mara_links63_idle(self.links,self.evidence,1,C.byref(C.c_float(depth))))

    def read(self,x):
        # Each source-to-destination weight is nonnegative in the bipartite bank.
        return [self.evidence.stable[i]/Q * ((self.links.edges[i//2] >> (4*(i%2))) & 15)/7
                for i in range(8*x+4,8*x+8)]


class Replay(Learner):
    def __init__(self,speakers,seed,*,route="replay",consolidate=True):
        super().__init__(speakers,seed)
        if route not in ("off","replay","shift"):
            raise ValueError("invalid replay route")
        self.route = route
        self.consolidate = consolidate
        self.banks = [Bank(1+(seed*31+i)%(2**64-1)) for i in range(N//4*2)]
        self.clock = 0
        self.replay_cost = 0.
        self.replay_path = 0.
        self.depth_seconds = 0.

    def observe(self,x,y):
        gain = self.energy*(1-self.rhythm.sleep_depth)
        event = super().observe(x,y)
        self.banks[2*(x//4)+y//4].pair(x%4,y%4,gain)
        return event

    def read(self,x):
        i = 2*(x//4)
        return self.banks[i].read(x%4)+self.banks[i+1].read(x%4)

    def reactivate(self,x,depth):
        support = self.read(x)
        if self.route=="shift":
            support = support[-1:]+support[:-1]
        row = self.memory[x]
        rate = .25*depth*self.energy
        total = sum(support)
        updated = [(p+rate*s)/(1+rate*total) for p,s in zip(row,support)]
        dw = dist(row,updated)
        burn = min(self.energy,self.cost.max_extra_cost,self.cost.delta_w_scale*dw)
        self.memory[x] = updated
        self.energy -= burn
        self.rhythm.adenosine += .16*burn*(1-self.rhythm.adenosine)
        self.replay_cost += burn
        self.replay_path += dw

    def advance(self,ticks=20):
        for _ in range(ticks):
            super().advance(1)
            d = self.rhythm.sleep_depth
            self.depth_seconds += .1*d
            self.banks[self.clock%len(self.banks)].age(d if self.consolidate else 0.)
            if self.route!="off":
                self.reactivate(self.clock%N,d)
            self.clock += 1

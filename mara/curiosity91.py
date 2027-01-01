"""Audience learning from pre-update prediction errors on shared associations."""
from math import dist
from .homeostasis import Homeostasis, clip
from .initiative90 import Initiative
from .metabolism import MetabolicConfig

N, K = 28, 8


class Learner(Initiative):
    def __init__(self,speakers,seed,plastic=True,scale=1.):
        super().__init__(speakers,seed,plastic)
        self.memory = [[1/K]*K for _ in range(N)]
        self.history = {sid:Homeostasis() for sid in self.weights}
        self.cost = MetabolicConfig(enabled=True,delta_w_scale=.11*scale)

    def observe(self,x,y):
        """Predict before learning, then charge only actual movement."""
        if type(x)!=int or type(y)!=int or not 0<=x<N or not 0<=y<K:
            raise ValueError("invalid observation")
        row = self.memory[x]
        error = 1-row[y]
        eta = .48*self.energy*(1-self.rhythm.sleep_depth)
        updated = [p+eta*((i==y)-p) for i,p in enumerate(row)]
        dw = dist(row,updated)
        burn = min(self.energy,self.cost.max_extra_cost,self.cost.delta_w_scale*dw)
        self.memory[x] = updated
        self.energy -= burn
        self.rhythm.exert(burn)
        return dict(error=error,dw=dw,burn=burn)

    def initiate(self):
        # The V90 receptive fields now interpolate between low and high energy.
        return self.choose(self.energy,1)

    def receive(self,sid,token,x,y):
        if not self.pending or type(token)!=int or self.pending[:2]!=(sid,token):
            raise ValueError("invalid receipt")
        event = self.observe(x,y)
        channel = self.history[sid]
        channel.observe(event["error"],self.energy)
        # Centre signed progress at the neutral V90 prior. Zero progress
        # causes zero initial pulse. Neither text nor source type enters here.
        signal = clip(.5+channel.progress)
        pulse = super().settle(sid,token,signal)
        return dict(**event,progress=channel.progress,pulse=pulse)

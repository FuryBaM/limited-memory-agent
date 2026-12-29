"""Hold the depth weights and V66 controller fixed, vary only the feature vector."""
import json
from statistics import mean
from diagnose_v67 import Core67, MetabolicConfig, CASES, series


class Probe(Core67):
    def __init__(self,seed):
        super().__init__(seed=seed,backend="py",precision="int4_sr",mode="off",
                         metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045))
        self.last = None
        self.samples = []

    def distribution(self,width,familiarity):
        p = super().distribution(width,familiarity)
        x = self.context
        if self.last is not None:
            try:
                self.context = self.last
                q = super().distribution(width,familiarity)
            finally:
                self.context = x
            shift = sum(i*(a-b) for i,(a,b) in enumerate(zip(p,q)))
            self.samples.append((sum(abs(a-b) for a,b in zip(p,q))/2,
                                 abs(shift),p.index(max(p))!=q.index(max(q))))
        self.last = x
        return p


def probe(seeds=range(40)):
    samples = []
    for seed in seeds:
        agent = Probe(seed)
        series("context",seed,*CASES["both"],agent=agent)
        samples.extend(agent.samples)
    tv,shift,changed = map(mean,zip(*samples))
    return dict(n=len(samples),total_variation=tv,absolute_depth_shift=shift,
                changed_argmax=changed)


if __name__=="__main__":
    print(json.dumps(probe()))

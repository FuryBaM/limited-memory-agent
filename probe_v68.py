"""Fixed-depth interventions for the noisy routes, outside the live controller."""
import json
from statistics import mean
from diagnose_v68 import Core68, MetabolicConfig, CASES, series, compare


class FixedDepth(Core68):
    def __init__(self,seed,depth,price):
        super().__init__(seed=seed,backend="py",precision="int4_sr",mode="off",
                         learn_depth=False,price=price,
                         metabolic_energy=MetabolicConfig(enabled=True,delta_w_scale=.045))
        self.depth_limit = depth

    def _levels(self,horizon):
        return range(1,min(horizon,self.depth_limit)+1)


def probe(seeds=range(40)):
    seeds = list(seeds)
    setting = CASES["both"]
    results = {}
    previous = None
    for depth in range(4):
        trials = [series("probe",seed,*setting,agent=FixedDepth(seed,depth,setting[2]))[0]
                  for seed in seeds]
        row = results[depth] = {k:mean(t["avg"][k] for t in trials)
                                for k in ("net","depth","cost","harm")}
        row["early"] = mean(t["early"]["net"] for t in trials)
        if previous:
            row["vs_previous"] = compare(trials,previous)
        previous = trials
    return results


if __name__=="__main__":
    print(json.dumps(probe(),indent=2))

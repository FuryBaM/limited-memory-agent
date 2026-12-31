"""Three-factor credit for the recurrent decision circuit."""
from math import isfinite
from .dialogue87 import Core87, Policy, SIZE

ETA = 2.
BOUND = 2.


class DopaminePolicy:
    def __init__(self, base=None, weights=None):
        # Keep migrated V87 expectations as a fixed prior.
        self.base = base or Policy()
        if weights is None:
            weights = [0.] * (3*SIZE)
        if (type(weights) is not list or len(weights)!=3*SIZE or
                any(type(w) not in (int,float) or not -BOUND<=w<=BOUND
                    or not isfinite(w) for w in weights)):
            raise ValueError("invalid V88 decision weights")
        self.weights = weights.copy()

    def dump(self):
        return self.base.dump()

    def value(self, action, active):
        return self.base.value(action,active) + sum(
            w*self.weights[action*SIZE+i] for i,w in active)

    def modulate(self, trace, pulse):
        credit = {}
        eligibility = 1.
        for action,active,_ in reversed(trace):
            for i,w in active:
                j = action*SIZE+i
                credit[j] = credit.get(j,0.) + eligibility*w
            eligibility *= .85
        change = 0.
        for j,e in credit.items():
            old = self.weights[j]
            self.weights[j] = min(BOUND,max(-BOUND,old+ETA*e*pulse))
            change += abs(self.weights[j]-old)
        return change


class Core88(Core87):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.echo_policy = DopaminePolicy(self.echo_policy)
        self.dopamine_enabled = True  # local intervention, independent of metabolism
        self.last_modulation = None

    def _process(self,packet,evidence):
        self.last_modulation = None
        self._dopamine_pulse = 0.
        return super()._process(packet,evidence)

    def _settle_policy(self,trace,cost,outcome=None):
        # Silence already costs energy. It produces no external teaching event.
        if outcome is None:
            return
        signal = self._dopamine_pulse if self.chemistry.enabled and self.dopamine_enabled else 0.
        change = self.echo_policy.modulate(trace,signal)
        self.last_modulation = dict(rpe=self.chemistry.rpe,dopamine=self.chemistry.dopamine,
                                    pulse=self._dopamine_pulse,signal=signal,dw=change,
                                    steps=len(trace))

    def dump_internal(self):
        return dict(version=88,base=super().dump_internal(),weights=self.echo_policy.weights.copy())

    def restore_internal(self,data):
        weights = None
        if isinstance(data,dict) and data.get("version")==88:
            if (set(data)!={"version","base","weights"} or type(data["base"])!=dict
                    or data["base"].get("version")!=87 or data["weights"] is None):
                raise ValueError("invalid V88 snapshot")
            weights,data = data["weights"],data["base"]
        super().restore_internal(data)
        self.echo_policy = DopaminePolicy(self.echo_policy,weights)
        self.last_modulation = None

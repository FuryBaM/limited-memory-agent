"""Finite phasic supply and experimental intrinsic reinforcement."""
from math import exp, isfinite
from .dialogue88 import Core88
from .homeostasis import clip

MODES = ("reserve","self","verified")


class Reserve:
    def __init__(self, level=1.):
        if type(level) not in (int,float) or not 0<=level<=1 or not isfinite(level):
            raise ValueError("invalid dopamine reserve")
        self.level = level

    def recover(self, seconds, energy):
        self.level = 1-(1-self.level)*exp(-.06*energy*seconds)

    def release(self, demand):
        pulse = self.level*demand
        self.level -= .6*abs(pulse)
        return pulse


def improvement(prediction, observed):
    """Reduction of squared error relative to an uninformative forecast."""
    return max(0.,(.5-observed)**2-(prediction-observed)**2)


class Core89(Core88):
    def __init__(self,*args,mode="verified",**kwargs):
        if mode not in MODES:
            raise ValueError("invalid V89 mode")
        super().__init__(*args,**kwargs)
        self.mode89 = mode
        self.reserve = Reserve()

    def advance_ns(self,delta):
        energy = self.energy
        super().advance_ns(delta)
        self.reserve.recover(delta/1e9,(energy+self.energy)/2)

    def _outcome_pulse(self,benefit,harm,expected_benefit,expected_harm):
        request = super()._outcome_pulse(benefit,harm,expected_benefit,expected_harm)
        pulse = self.reserve.release(request)
        self.chemistry.dopamine = clip(self.chemistry.dopamine-request+pulse,-1.)
        return pulse

    def rehearse(self,contest):
        super().rehearse(contest)
        # Store a pre-outcome proxy of success alongside the existing trace.
        contest.forecast89 = .5+.5*clip(contest.margin)

    def _bonus(self,prediction,observed):
        demand = improvement(prediction,observed)
        pulse = self.reserve.release(min(demand,1-self.chemistry.dopamine))
        self.chemistry.dopamine += pulse
        return pulse

    def _process(self,packet,evidence):
        previous = self._eligibility
        self._pending_prediction = previous[3] if previous else None
        result = super()._process(packet,evidence)
        if self._eligibility is not None and self._eligibility is not previous:
            token,trace,cost = self._eligibility
            prediction = evidence.forecast89
            self._eligibility = (token,trace,cost,prediction)
            if self.mode89=="self" and self.chemistry.enabled and self.dopamine_enabled:
                signal = self._bonus(prediction,prediction)
                self.last_modulation = dict(intrinsic=signal,signal=signal,
                    dw=self.echo_policy.modulate(trace,signal),reserve=self.reserve.level)
        return result

    def _settle_policy(self,trace,cost,outcome=None):
        if outcome is None:
            return
        bonus = 0.
        if self.mode89=="verified" and self.chemistry.enabled and self.dopamine_enabled:
            bonus = self._bonus(self._pending_prediction,outcome.benefit*(1-outcome.harm))
        external = self._dopamine_pulse
        self._dopamine_pulse += bonus
        super()._settle_policy(trace,cost,outcome)
        self.last_modulation.update(external=external,intrinsic=bonus,reserve=self.reserve.level)

    def dump_internal(self):
        return dict(version=89,base=super().dump_internal(),mode=self.mode89,
                    reserve=self.reserve.level)

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==89:
            if (set(data)!={"version","base","mode","reserve"} or data["mode"] not in MODES
                    or type(data["base"])!=dict or data["base"].get("version")!=88):
                raise ValueError("invalid V89 snapshot")
            self.reserve = Reserve(data["reserve"])
            self.mode89 = data["mode"]
            data = data["base"]
        super().restore_internal(data)

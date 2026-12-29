"""Within-decision eligibility and slow adaptation of the learning rate."""
from dataclasses import asdict, dataclass
from .contracts import unit
from .dialogue67 import adapt, dot
from .dialogue68 import Core68
from .homeostasis import clip


@dataclass(frozen=True)
class Laws:
    trace: float = .85
    eta: float = .22
    meta: float = .06
    temperature: float = .04

    def __post_init__(self):
        for v in asdict(self).values():
            unit(v)
        if self.temperature<.001 or not .02<=self.eta<=.6:
            raise ValueError("unstable planning parameters")


class Core69(Core68):
    def __init__(self,*args,laws=Laws(),**kw):
        super().__init__(*args,**kw)
        if not isinstance(laws,Laws) or not self.memory.room(2,optional=True):
            raise ValueError("invalid laws or insufficient memory")
        self.memory.context_slots += 2
        self.memory.check()
        self.laws = laws
        self.eta = laws.eta
        self.fast_loss = self.slow_loss = None

    def _temperature(self):
        return self.laws.temperature+.08*self.chemistry.noradrenaline

    def _learn_passes(self):
        # Backward discounted credit is equivalent to decaying each earlier
        # input's eligibility across the completed passes of this one decision.
        credit = error = 0.
        rate = clip(self.eta*self.chemistry.plasticity)
        for i in reversed(range(len(self.feedback))):
            item = self.feedback[i]
            credit = item["reward"]+self.laws.trace*credit
            item["credit"] = credit
            w,x = self.margins[i],self.inputs[i]
            error += abs(credit-dot(w,x))
            adapt(w,x,credit,rate)
        if self.feedback:
            error = clip(error/len(self.feedback))
            if self.fast_loss is None:
                self.fast_loss = self.slow_loss = error
            self.fast_loss += .30*(error-self.fast_loss)
            self.slow_loss += .04*(error-self.slow_loss)
            self.eta = clip(self.eta+self.laws.meta*(self.slow_loss-self.fast_loss),.02,.6)

    def dump_internal(self):
        return dict(version=69,base=super().dump_internal(),laws=asdict(self.laws),
                    eta=self.eta,fast=self.fast_loss,slow=self.slow_loss)

    def restore_internal(self,data):
        if not isinstance(data,dict) or data.get("version")!=69:
            return super().restore_internal(data)
        if (set(data)!={"version","base","laws","eta","fast","slow"}
                or type(data["base"])!=dict or data["base"].get("version")!=68
                or type(data["laws"])!=dict or set(data["laws"])!=set(asdict(Laws()))
                or (data["fast"] is None)!=(data["slow"] is None)):
            raise ValueError("invalid V69 snapshot")
        laws = Laws(**data["laws"])
        unit(data["eta"])
        if not .02<=data["eta"]<=.6:
            raise ValueError("invalid eta")
        if data["fast"] is not None:
            unit(data["fast"])
            unit(data["slow"])
        super().restore_internal(data["base"])
        self.laws,self.eta = laws,data["eta"]
        self.fast_loss,self.slow_loss = data["fast"],data["slow"]

"""Dimensionless functional modulators, not physiological concentrations."""
from dataclasses import asdict, dataclass, fields
from math import isfinite


def clip(x, low=0., high=1.):
    return max(low, min(high, x))


@dataclass(slots=True)
class Homeostasis:
    enabled: bool = True
    dopamine: float = 0.
    noradrenaline: float = 0.
    serotonin: float = .5
    acetylcholine: float = 0.
    cortisol: float = 0.
    adenosine: float = 0.
    slow_error: float | None = None
    fast_error: float | None = None
    progress: float = 0.
    rpe: float | None = None
    coupling: float = .5
    sleep_depth: float = 0.

    def observe(self, error, energy):
        # Two timescales on the same completed predictions. No measurement
        # is different from a perfect prediction.
        self.rpe = None
        self.sleep_depth = 0.
        self.dopamine *= .67
        if error is not None:
            if self.slow_error is None:
                self.slow_error = self.fast_error = error
            self.slow_error += .05*(error-self.slow_error)
            self.fast_error += .32*(error-self.fast_error)
            self.progress = self.slow_error-self.fast_error
            self.coupling = clip(self.coupling + .08*self.acetylcholine*self.progress)
        else:
            self.progress *= .85
        self.noradrenaline = .58*self.noradrenaline + .42*(error or 0.)
        self.cortisol = .92*self.cortisol + .08*(.75*self.noradrenaline+.25*(1-energy))
        self.serotonin += .09*(.5+.25*self.dopamine-.35*self.cortisol-self.serotonin)
        self.serotonin = clip(self.serotonin)
        focus = self.noradrenaline + self.coupling*self.progress - .3*self.adenosine
        self.acetylcholine = .68*self.acetylcholine + .32*clip(focus)

    def outcome(self, benefit, harm, expected_benefit, expected_harm):
        self.rpe = ((benefit-expected_benefit)-1.5*(harm-expected_harm))/2.5
        baseline = .6*self.dopamine
        self.dopamine = clip(baseline + self.rpe, -1.)
        self.cortisol += .2*harm*(1-self.cortisol)
        return self.dopamine - baseline

    def exert(self, cost):
        self.adenosine = clip(.975*self.adenosine + .012 + .19*cost + .018*self.noradrenaline)

    def rest(self):
        self.sleep_depth = self.adenosine*(1-.65*self.noradrenaline)
        self.dopamine *= .55
        self.rpe = None
        self.noradrenaline *= .55
        self.acetylcholine *= .65
        self.progress *= .7
        self.cortisol *= .83
        self.serotonin += .2*(.5-self.serotonin)
        self.adenosine *= .84-.14*self.sleep_depth

    @property
    def attention(self):
        return 1+.8*self.acetylcholine-.3*self.adenosine if self.enabled else 1.

    @property
    def plasticity(self):
        return (1+.8*self.acetylcholine+.35*self.noradrenaline+.2*abs(self.dopamine)
                -.45*self.adenosine-.3*self.cortisol) if self.enabled else 1.

    @property
    def effort(self):
        return (1+.9*self.adenosine+.65*self.cortisol+.3*(.5-self.serotonin)
                -.22*self.dopamine) if self.enabled else 1.

    def dump(self):
        return dict(version=47, **asdict(self))

    @classmethod
    def load(cls, data):
        if (type(data) is not dict or data.get("version") != 47
                or set(data) != {"version", *(f.name for f in fields(cls))}
                or type(data["enabled"]) is not bool
                or (data["slow_error"] is None) != (data["fast_error"] is None)):
            raise ValueError("invalid homeostasis snapshot")
        for key, x in data.items():
            if key in ("enabled", "version") or (x is None and key in ("slow_error","fast_error","rpe")):
                continue
            low = -1 if key in ("dopamine", "progress", "rpe") else 0
            if type(x) not in (float, int) or not isfinite(x) or not low <= x <= 1:
                raise ValueError("invalid modulator")
        return cls(**{k:v for k,v in data.items() if k != "version"})

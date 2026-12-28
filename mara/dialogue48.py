"""Time-driven energy balance and continuous competition between rest and activity."""
from math import exp, isfinite
from .dialogue46 import Core46, LINK
from .dialogue47 import Core47, ModulatedField
from .field import DEFAULT_REGEN
from .homeostasis import Homeostasis, clip
from .idle import IdleResult
from .sequence import NEXT

SECOND = 1_000_000_000
STEP = SECOND // 10
DT = STEP / SECOND


class Rhythm(Homeostasis):
    persistence = .95

    def observe(self, error, energy):
        depth = self.sleep_depth
        super().observe(error, energy)
        # Sensory mismatch recruits activity even during deep rest.
        self.sleep_depth = depth * exp(-1.8*(error or 0.))

    def exert(self, cost):
        self.adenosine = clip(self.adenosine + (.16*cost + .01*self.noradrenaline)
                              * (1-self.adenosine))

    def step(self, energy):
        # Two competing drives and positive feedback from the current depth.
        # No prescribed phase, cycle period or binary sleeping state.
        rest = self.adenosine + .18*(1-energy) + self.persistence*self.sleep_depth
        wake = .98 + .65*self.noradrenaline
        target = 1/(1+exp(10*(wake-rest)))
        self.sleep_depth += (1-exp(-1.85*DT))*(target-self.sleep_depth)
        d = self.sleep_depth
        active = 1-d
        self.adenosine += DT*(.021*active*(1-self.adenosine)-.07*d*self.adenosine)
        self.noradrenaline *= exp(-DT*(.29+.4*d))
        self.cortisol *= exp(-DT*(.035+.15*d))
        self.serotonin += (1-exp(-.2*DT))*(.5-self.serotonin)
        self.dopamine *= exp(-.45*DT)
        self.acetylcholine *= exp(-.28*DT)
        self.progress *= exp(-.15*DT)
        self.rpe = None
        recovery = (DEFAULT_REGEN*active+.10*d)*(1-energy)
        demand = .009*active*(1+self.noradrenaline+.4*self.cortisol)
        return clip(energy + DT*(recovery-demand))


class TimedField(ModulatedField):
    def modulate(self, pending, contest):
        pending = super().modulate(pending, contest)
        depth = self.state.sleep_depth
        # Reduce the resources available for speech, not for observation.
        for answer in contest.activations:
            contest.activations[answer] *= 1-depth
        contest.effort_factor = getattr(contest, "effort_factor", 1.)*(1+depth)
        return pending


class Core48(Core47):
    event_type = TimedField
    idle_gain = 0.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chemistry = Rhythm(enabled=self.chemistry.enabled)
        self.field.regen = self.field.rest_gain = 0.
        self.elapsed_ns = 0

    def advance(self, seconds):
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
            raise ValueError("expected nonnegative elapsed seconds")
        self.advance_ns(round(seconds*SECOND))

    def _step(self, index):
        self.field.energy = self.chemistry.step(self.energy)

    def _consolidate(self):
        for row in self.associative.semantic.rows:
            if row.role in (NEXT, LINK):
                support = max(0., row.heat-1)/(1+row.heat)
                row.strength += .04*self.chemistry.sleep_depth*support*(1-row.strength)

    def advance_ns(self, delta):
        if type(delta) is not int or delta < 0 or self.elapsed_ns+delta >= 2**63:
            raise ValueError("invalid elapsed nanoseconds")
        end = self.elapsed_ns+delta
        for index in range(self.elapsed_ns//STEP+1, end//STEP+1):
            if self.idle.previous_energy is None:
                self.idle.previous_energy = self.energy
            self._step(index)
            if index % (SECOND//STEP) == 0:
                # Keep normal maintenance, skipping V47's externally imposed rest.
                Core46.tick_idle(self)
                if not self.field.frozen and not self.associative.frozen:
                    self._consolidate()
        self.elapsed_ns = end

    def tick_idle(self, renderer=None):
        self.advance(1)
        return IdleResult()

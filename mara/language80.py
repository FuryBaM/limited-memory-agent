"""Local plasticity on the 24 existing context rows. No operation policy."""
from dataclasses import dataclass, field
from math import exp, sqrt, isfinite

from .language77 import AssociativeLanguage, key, spans
from .language78 import SpreadingLanguage


@dataclass
class Pulse:
    active: dict = field(default_factory=dict)
    flux: float = 0.
    depth: int = 0
    supply: float = 1.
    spread: bool = True

    def excite(self, index, current):
        self.active[index] = max(self.active.get(index, 0.), current)


@dataclass
class Contact:
    gain: float = 1.
    eligibility: float = 0.


class LocalLanguage(SpreadingLanguage):
    def __init__(self):
        super().__init__()
        self.contacts = {}
        self.average_error = 1.
        self.forecast = (0, 0.)
        self._pulse = None

    def _observe(self, focus, others):
        super()._observe(focus, others)
        if focus in self.traces:
            if focus not in self.contacts:
                for old in self.contacts.keys() - self.traces.keys():
                    del self.contacts[old]
                self.contacts[focus] = Contact()
            if self._pulse is not None:
                self._pulse.excite(focus, self._pulse.supply)

    def _expand(self, focus):
        # Each crossing attenuates. A revisit can propagate only a stronger signal.
        pulse = self._pulse or Pulse()
        if not pulse.spread or focus not in self.traces:
            return {}
        pulse.excite(focus, pulse.supply)
        best = {focus: 1.}
        wave = best.copy()
        depth = 0
        while wave:
            following = {}
            for start, amplitude in wave.items():
                for dest, overlap in AssociativeLanguage._expand(self, start):
                    gain = sqrt(self.contacts[start].gain * self.contacts[dest].gain)
                    current = amplitude * min(.99, overlap*gain) * pulse.supply
                    if current > best.get(dest, 1e-8):
                        following[dest] = best[dest] = current
                        pulse.excite(dest, current)
                        pulse.flux += current
            if following:
                depth += 1
            wave = following
        pulse.depth = max(pulse.depth, depth)
        del best[focus]
        return best

    def propagate(self, text, energy, spread=True):
        # Shared saturation, independent of text, surprise and semantic roles.
        pulse = Pulse(supply=min(1., 1.05*energy/(.05+energy)), spread=spread)
        self._pulse = pulse
        try:
            word, score = self.recall(text)
        finally:
            self._pulse = None
        return word, score, pulse

    def fade(self, seconds):
        factor = exp(-seconds/20.)
        for row in self.contacts.values():
            row.eligibility *= factor

    def stage_extra(self):
        """Optional extra weights in the same atomic update."""
        return None

    def rollback_extra(self, checkpoint):
        pass

    def integrate(self, text, pulse, prediction, energy, config, feedback=True):
        words = spans(text)
        previous, score = self.forecast
        error = 1 + score**2 - 2*score*(previous == key(words[-1])) if words else self.average_error
        delta = self.average_error - error
        self.average_error -= .1*delta
        self.forecast = (key(prediction[0]) if prediction[0] else 0, prediction[1])
        # Bound the absolute L2 drift of all gains by the available energy.
        drive = .15*delta*pulse.supply*feedback
        norm = sqrt(sum(c.eligibility**2 for c in self.contacts.values()))
        drive *= min(1., energy/max(1e-15, abs(drive)*norm*config.delta_w_scale))
        drift = 0.
        for row in self.contacts.values():
            new = min(1.8, max(.2, row.gain + drive*row.eligibility))
            drift += (new-row.gain)**2
            row.gain = new
            row.eligibility *= .85
        # An utterance is one atomic packed update, never partially committed.
        change = (0., 0.)
        if energy > 0:
            checkpoint = self.stage_extra()
            old = self.weights, self.context, self.alphabet, self.traces, self.contacts
            self.weights = type(self.weights).from_buffer_copy(self.weights)
            self.context = type(self.context).from_buffer_copy(self.context)
            self.traces = self.traces.copy()
            self.contacts = self.contacts.copy()
            self._pulse = pulse
            committed = False
            active = pulse.active.copy()
            try:
                candidate = self.metered_learn(text)
                required = config.delta_w_scale*sqrt(drift+sum(x*x for x in candidate))
                if min(config.max_extra_cost, required) <= energy:
                    change = candidate
                    committed = True
            finally:
                self._pulse = None
                if not committed:
                    self.weights, self.context, self.alphabet, self.traces, self.contacts = old
                    self.rollback_extra(checkpoint)
                    pulse.active = active
        for index, activity in pulse.active.items():
            row = self.contacts.get(index)
            if row:
                row.eligibility += (1-row.eligibility)*activity
        return change, dict(error=error, modulation=delta, drift=sqrt(drift))

    def local_state(self):
        return dict(average=self.average_error, forecast=list(self.forecast),
                    rows=[[k, c.gain, c.eligibility] for k,c in self.contacts.items()])

    def restore_extra(self, data):
        super().restore_extra(data)
        self.contacts = {k: Contact() for k in self.traces}

    def restore_local(self, data):
        def unit(x, lo=0., hi=1.):
            return type(x) in (float, int) and lo <= x <= hi and isfinite(x)
        if (type(data)!=dict or set(data)!={"average","forecast","rows"}
                or not unit(data["average"], 0., 2.) or type(data["rows"])!=list
                or len(data["rows"])!=len(self.traces)):
            raise ValueError("invalid local state")
        f = data["forecast"]
        if (type(f)!=list or len(f)!=2 or type(f[0])!=int or not 0<=f[0]<2**32
                or not unit(f[1])):
            raise ValueError("invalid prediction")
        rows = {}
        for item in data["rows"]:
            if (type(item)!=list or len(item)!=3 or type(item[0])!=int
                    or item[0] not in self.traces or item[0] in rows
                    or not unit(item[1],.2,1.8) or not unit(item[2])):
                raise ValueError("invalid contact")
            rows[item[0]] = Contact(*item[1:])
        self.contacts = rows
        self.average_error = data["average"]
        self.forecast = tuple(f)

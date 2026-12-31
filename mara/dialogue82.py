"""Reciprocal perception, associative memory and motor populations."""
from math import hypot

from .areas82 import Areas
from .dialogue47 import ModulatedField
from .dialogue70 import QUANTUM
from .dialogue80 import LocalField
from .dialogue81 import Core81, MotorCompetition, UNIT


class AreaCompetition(MotorCompetition):
    area_signal = ()
    motor_source = "broca82"
    margin = 0.

    def motor_cost(self, text, scale):
        # Only the onset is known before decoding. V81 settles actual length.
        return UNIT*scale*bool(text)


class CoupledField(LocalField):
    def competition(self):
        contest = AreaCompetition(self.cue)
        contest.sources = self.sources
        return contest

    def activate(self, contest):
        core = self.core60
        core.activity80 = None
        speaker = core.memory.speakers.get(self.sid)
        if (self.sid != core.language_sid or core.locked or
                (speaker and (speaker.locked or speaker.cold))):
            return
        contest.area_signal, contest.margin = core.areas.excite(
            core.language, self.prefix, core.energy, core.spread80)
        # Separate V80 prediction for subsequent feedback, never a motor cue.
        word, support, pulse = core.language.propagate(self.prefix, core.energy, core.spread80)
        contest.pulse80 = pulse
        contest.prediction80 = word, support
        contest.language_input = self.prefix
        flux = sum(sum(v.values()) for v in core.areas.state.values())/8
        contest.search_cost = min(core.energy, QUANTUM*(pulse.flux+flux))

    def modulate(self, pending, contest):
        contest.activations.clear()
        strength = contest.margin*self.core60.motor.response(contest.area_signal)
        if strength:
            contest.offer("@motor", strength)
        return ModulatedField.modulate(self, pending, contest)


class Core82(Core81):
    event_type = CoupledField

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        if not self.memory.room(1,optional=True):
            raise ValueError("insufficient activation budget")
        self.memory.context_slots += 1
        self.memory.check()
        self.areas = Areas()

    def motor_signal(self, evidence):
        return evidence.area_signal

    def auditory_return(self, cue, text):
        self.motor.hear_self(cue,cue)
        self.areas.echo(cue)

    def learn_motor(self, text, available, scale):
        pairs, dw = self.areas.connect(self.language,text,available,scale)
        return hypot(dw,self.motor.learn(pairs,max(0.,available-scale*dw),scale))

    def advance_ns(self, delta):
        super().advance_ns(delta)
        if delta>0:
            self.areas.rest(delta/1e9,self.energy)

    def new_session(self, speaker_id):
        trust = super().new_session(speaker_id)
        if speaker_id==self.language_sid:
            self.areas.state = {k:{} for k in "wmb"}
            self.areas.source = "idle"
        return trust

    def dump_internal(self):
        return dict(version=82, base=super().dump_internal(), areas=self.areas.dump())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==82:
            if (set(data)!={"version","base","areas"} or type(data["base"])!=dict
                    or data["base"].get("version")!=81):
                raise ValueError("invalid V82 snapshot")
            self.areas = Areas.restore(data["areas"])
            return super().restore_internal(data["base"])
        super().restore_internal(data)
        self.motor.echo = self.motor.recent = ()
        self.motor.strength = 0.

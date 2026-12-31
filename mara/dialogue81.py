"""V81. Separate externally learned motor sequences and price their actual output."""
from math import hypot

from .broca81 import Broca, LIMIT, pattern
from .core import impulse
from .dialogue80 import Core80, LocalField
from .field import EFFORT
from .language77 import spans
from .sequence import PredictiveCompetition

UNIT = EFFORT["engage"]/16
RESERVE = 8  # five alphabet blocks plus outcome gains, echo and eligibility


def sensory_pairs(text):
    # Only the external channel supplies labels to the motor area.
    sequence = " ".join(text.split())
    units = dict.fromkeys([*spans(sequence), sequence])
    return [(pattern(s), s) for s in units if 0<len(s)<=LIMIT]


class MotorCompetition(PredictiveCompetition):
    def motor_cost(self, text, scale):
        # Estimate before release. Settlement uses only the symbols actually sent.
        return min(LIMIT,len(text.partition(" ")[0]))*UNIT*scale


class SpeechField(LocalField):
    def competition(self):
        contest = MotorCompetition(self.cue)
        contest.sources = self.sources
        return contest

    def modulate(self, pending, contest):
        result = super().modulate(pending,contest)
        core = self.core60
        if self.sid!=core.language_sid or core.locked:
            contest.activations.clear()
        else:
            for candidate in contest.activations:
                contest.activations[candidate] *= core.motor.response(pattern(candidate))
        return result


class Core81(Core80):
    event_type = SpeechField
    motor_event = None

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        if not self.memory.room(RESERVE,optional=True):
            raise ValueError("insufficient motor budget")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.motor = Broca()

    def _credit(self, sid, speaker):
        if (sid==self.language_sid and speaker.pending_turn.action=="engage"
                and not self.field.frozen and not self.associative.frozen):
            self.motor.settle(self.field.prev_delta)
        super()._credit(sid,speaker)

    def motor_signal(self, evidence):
        return pattern(evidence.output)

    def auditory_return(self, cue, text):
        self.motor.hear_self(cue,pattern(text))

    def _turn(self,o,s,nodes,signal,tokens,evidence=0.):
        decision = super()._turn(o,s,nodes,signal,tokens,evidence)
        if not isinstance(evidence,MotorCompetition):
            return decision
        self.motor_event = None
        if not decision.allow_speech:
            return decision
        # The decoder has no reference to the core, candidate string or speaker.
        cue = self.motor_signal(evidence)
        scale = self.metabolism.effort_scale(o.speaker_id, evidence.familiarity)
        price = UNIT*scale*getattr(evidence,"effort_factor",1.)
        budget = max(0.,self.energy-getattr(evidence,"search_cost",0.))
        credits = int(budget/price) if price>0 else LIMIT
        text = self.motor.render(cue, credits)
        evidence.output = text
        evidence.emitted_cost = sum(price for _ in text)
        if not text:
            s.pending_turn = None
            self.field.last_action = "silence"
            return impulse("SILENCE","none",s.trust,["motor"])
        evidence.sources[text] = getattr(evidence,"motor_source","broca81")
        self.motor_event = dict(source="self", symbols=len(text), unit=price,
                                cost=evidence.emitted_cost)
        if not self.field.frozen and not self.associative.frozen:
            self.auditory_return(cue,text)
        return decision

    def _language_delta(self,sid,evidence):
        # Preserve the motor budget through the atomic V80 plasticity update.
        if not isinstance(evidence,MotorCompetition):
            return super()._language_delta(sid,evidence)
        flow = getattr(evidence,"search_cost",0.)
        reserved = flow+getattr(evidence,"emitted_cost",0.)
        evidence.search_cost = reserved
        try:
            dw = super()._language_delta(sid,evidence)
        finally:
            evidence.search_cost = flow
        if self.activity80 is None:
            return dw
        scale = self.metabolism.config.delta_w_scale
        available = max(0.,self.energy-reserved-scale*dw)
        motor_dw = self.learn_motor(evidence.language_input,available,scale)
        self.activity80["motor_dw"] = motor_dw
        return hypot(dw,motor_dw)

    def learn_motor(self, text, available, scale):
        return self.motor.learn(sensory_pairs(text),available,scale)

    def advance_ns(self,delta):
        super().advance_ns(delta)
        self.motor.fade(delta/1e9)

    def new_session(self,speaker_id):
        trust = super().new_session(speaker_id)
        if speaker_id==self.language_sid:
            self.motor.echo = self.motor.recent = ()
            self.motor.strength = 0.
        return trust

    def dump_internal(self):
        return dict(version=81, base=super().dump_internal(), motor=self.motor.dump())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==81:
            if (set(data)!={"version","base","motor"} or type(data["base"])!=dict
                    or data["base"].get("version")!=80):
                raise ValueError("invalid V81 snapshot")
            self.motor = Broca.restore(data["motor"])
            data = data["base"]
        super().restore_internal(data)

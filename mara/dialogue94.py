"""Speech sequence planning under the existing social and metabolic gates."""
from math import hypot
from . import idle
from .dialogue81 import UNIT
from .dialogue87 import SAY, WAIT, tiles
from .initiative90 import contact_weight
from .homeostasis import clip
from .dialogue85 import ContextLanguage
from .dialogue89 import Core89
from .language77 import key
from .speech94 import Speech, ROWS, signal, tokens
from .dialogue70 import QUANTUM


class CompactLanguage(ContextLanguage):
    trace_capacity = ContextLanguage.trace_capacity-ROWS


class Core94(Core89):
    language_type = CompactLanguage

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not self.memory.room(ROWS,optional=True):
            raise ValueError("insufficient speech budget")
        self.memory.context_slots += ROWS
        self.memory.check()
        self.speech = Speech(self.field.seed)

    _prior94 = ""

    def hear(self,text,sid="A"):
        frame = self.memory.working.get(sid)
        self._prior94 = frame.previous if frame and frame.role=="@events45" else ""
        try:
            return super().hear(text,sid)
        finally:
            self._prior94 = ""

    def learn_motor(self,text,available,scale):
        words = tokens(text)
        if not words or self.locked or not self._available(self.language_sid):
            return 0.
        pairs = [(signal(key(w)),w) for w in words]
        motor = self.motor.learn(pairs,available,scale)
        dw = self.speech.learn(words,self.energy,self.chemistry.sleep_depth,
                               max(0.,available-scale*motor),scale,self._prior94)
        old = super().learn_motor(text,max(0.,available-scale*(motor+dw)),scale)
        return hypot(old,motor,dw)

    def rehearse(self,contest):
        if hasattr(contest,"language_input") and self._available(self.language_sid):
            ids = [key(w) for w in tokens(contest.language_input)]
            plan,margin = self.speech.plan(ids,contest.language_input)
            if plan:
                contest.area_signal,contest.margin = plan[0],margin
                contest.search_cost += len(plan)*QUANTUM
                contest.sequence94 = plan
        super().rehearse(contest)

    def motor_signal(self,evidence):
        sequence = getattr(evidence,"sequence94",())
        if sequence and sequence[0]==evidence.area_signal:
            evidence.motor_source = "broca94"
            return sequence
        return super().motor_signal(evidence)

    def auditory_return(self,cue,text):
        if cue and isinstance(cue[0],tuple):
            cue = cue[min(len(cue),len(text.split()))-1]
        super().auditory_return(cue,text)

    def _replay_depths(self,depths):
        self._depths94 = tuple(depths)

    def _sleep94(self,depths):
        if not self.locked:
            cost = self.speech.sleep(depths,self.energy,self.metabolism.config.delta_w_scale)
            self.field.energy -= cost
            self.chemistry.adenosine += .16*cost*(1-self.chemistry.adenosine)

    def _batch(self,first,count):
        self._depths94 = ()
        super()._batch(first,count)
        self._sleep94(self._depths94)

    def _single_depth(self):
        super()._single_depth()
        self._sleep94((self.chemistry.sleep_depth,))

    def listen(self):
        """One model second with an opportunity to speak, no synthetic observation."""
        self.advance(1)
        sid = self.language_sid
        if (not self._available(sid) or self.action_token(sid) or self.idle.waiting
                or self.idle.cooldown or self.self_regulation.stress!="calm"
                or idle.target(self.memory.speakers,self.speaker_tactics,self.self_regulation)[1]!=sid):
            return ""
        plan,confidence = self.speech.plan([])
        if not plan or self.energy<UNIT:
            return ""
        active = tiles((0.,confidence,confidence,0.))
        value = self.echo_policy.value(SAY,active)-self.echo_policy.value(WAIT,active)
        expected = clip(value*confidence+self.chemistry.progress)
        weight = contact_weight(expected,UNIT*len(plan),self.energy,self.chemistry.sleep_depth)
        if self._rng("speech94").random()>=weight/(1+weight):
            return ""
        text = self.motor.render(plan,int(self.energy/UNIT))
        if text:
            self.field.energy -= len(text)*UNIT
            self.auditory_return(plan,text)
            self.idle.cooldown = idle.COOLDOWN
            self.idle.waiting,self.idle.age = sid,0
        return text

    def dump_internal(self):
        return dict(version=94,base=super().dump_internal(),speech=self.speech.dump())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==94:
            if (set(data)!={"version","base","speech"} or type(data["base"])!=dict
                    or data["base"].get("version")!=89):
                raise ValueError("invalid V94 snapshot")
            self.speech = Speech.restore(data["speech"],self.field.seed)
            data = data["base"]
        super().restore_internal(data)

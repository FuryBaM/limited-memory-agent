"""A character continuation can compete for speech before the utterance trains it."""
from .contracts import identity
from .dialogue75 import Core75
from .language76 import Language, validate

RESERVE = 6  # five packed 32-lane alphabet vectors plus layer identity


class LanguageField(Core75.event_type):
    def __init__(self,core,sid,text):
        super().__init__(core,sid,text)
        self.prefix = text

    def activate(self,contest):
        super().activate(contest)
        core = self.core60
        speaker = core.memory.speakers.get(self.sid)
        if self.sid!=core.language_sid or (speaker and (speaker.locked or speaker.cold)):
            return
        suffix,confidence = core.language.complete(self.prefix)
        answer = suffix.strip()
        if answer and confidence>contest.activations.get(answer,0.):
            self.sources[answer] = "characters76"
            contest.offer(answer,confidence)

    def record(self,layer,history,output,error,familiarity):
        super().record(layer,history,output,error,familiarity)
        core = self.core60
        if not core.meter_language and self.sid==core.language_sid and core._available(self.sid):
            core.language.learn(self.prefix)


class Core76(Core75):
    event_type = LanguageField
    language_type = Language
    meter_language = False

    def __init__(self,*args,language_sid="A",**kwargs):
        identity(language_sid)
        super().__init__(*args,**kwargs)
        if not self.memory.room(RESERVE,optional=True):
            raise ValueError("insufficient character layer budget")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.language_sid = language_sid
        self.language = self.language_type()

    def hear(self,text,sid="A"):
        validate(text)
        return super().hear(text,sid)

    def dump_internal(self):
        return dict(version=76,base=super().dump_internal(),sid=self.language_sid,
                    language=self.language.dump())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==76:
            if (set(data)!={"version","base","sid","language"} or type(data["base"])!=dict
                    or data["base"].get("version")!=74):
                raise ValueError("invalid V76 snapshot")
            identity(data["sid"])
            self.language_sid = data["sid"]
            self.language = self.language_type.restore(data["language"])
            data = data["base"]
        super().restore_internal(data)

"""Memory-driven predictions compete with ordinary character continuations."""
from .dialogue76 import Core76, LanguageField
from .language77 import AssociativeLanguage


class RecallField(LanguageField):
    def activate(self,contest):
        super().activate(contest)
        core = self.core60
        s = core.memory.speakers.get(self.sid)
        if self.sid!=core.language_sid or (s and (s.locked or s.cold)):
            return
        word,support = core.language.recall(self.prefix)
        if support>contest.activations.get(word,0.):
            self.sources[word] = "associations77"
            contest.offer(word,support)


class Core77(Core76):
    event_type = RecallField
    language_type = AssociativeLanguage

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        if not self.memory.room(self.language.trace_capacity,optional=True):
            raise ValueError("insufficient V77 trace budget")
        self.memory.context_slots += self.language.trace_capacity
        self.memory.check()

    def dump_internal(self):
        return dict(version=77,base=super().dump_internal(),extra=self.language.extra())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==77:
            if (set(data)!={"version","base","extra"} or type(data["base"])!=dict
                    or data["base"].get("version")!=76):
                raise ValueError("invalid V77 snapshot")
            super().restore_internal(data["base"])
            self.language.restore_extra(data["extra"])
        else:
            super().restore_internal(data)

"""Energy-priced competition over optional language operations."""
from math import hypot

from .allocation79 import Allocation
from .dialogue76 import LanguageField
from .dialogue78 import Core78
from .metabolism import MetabolicConfig

RESERVE = 7  # four estimates, price, pending forecast pair, latest decision


class BudgetField(LanguageField):
    def activate(self, contest):
        super().activate(contest)
        core = self.core60
        core.last_operation = None
        speaker = core.memory.speakers.get(self.sid)
        if (self.sid != core.language_sid or core.locked or
                (speaker and (speaker.locked or speaker.cold))):
            return
        if core.field.frozen or core.associative.frozen or not core.context_enabled:
            word, support = core.language.recall(self.prefix, bridge=False)
        else:
            core.last_operation, (word, support) = core.allocation.begin(
                core.language, self.prefix, core.energy)
            contest.language_input = self.prefix
            contest.operation79 = core.last_operation
            contest.search_cost = core.last_operation["cost"]
        if word and support > contest.activations.get(word, 0.):
            self.sources[word] = "associations79"
            contest.offer(word, support)


class Core79(Core78):
    event_type = BudgetField

    def __init__(self, *args, metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045), **kw):
        super().__init__(*args, metabolic_energy=metabolic_energy, **kw)
        if not self.memory.room(RESERVE, optional=True):
            raise ValueError("insufficient allocation budget")
        self.memory.context_slots += RESERVE
        self.memory.check()
        self.allocation = Allocation()
        self.last_operation = None

    def _language_delta(self, sid, evidence):
        self.language_change = (0., 0.)
        decision = getattr(evidence, "operation79", None)
        if decision is not None:
            if not evidence.receptive or not self._available(sid):
                self.allocation.pending = None
            elif decision["op"] == "write":
                self.language_change = self.allocation.write(
                    self.language, evidence.language_input, decision, self.energy, self.metabolism.config)
        return hypot(*self.language_change)

    def new_session(self, speaker_id):
        trust = super().new_session(speaker_id)
        if speaker_id == self.language_sid:
            self.allocation.pending = None
        return trust

    def dump_internal(self):
        return dict(version=79, base=super().dump_internal(), allocation=self.allocation.dump())

    def restore_internal(self, data):
        if isinstance(data, dict) and data.get("version")==79:
            if (set(data)!={"version","base","allocation"} or type(data["base"])!=dict
                    or data["base"].get("version")!=78):
                raise ValueError("invalid V79 snapshot")
            self.allocation = Allocation.restore(data["allocation"])
            data = data["base"]
        super().restore_internal(data)

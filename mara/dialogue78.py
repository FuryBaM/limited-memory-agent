"""Commit language learning after competition and before the metabolic bill."""
from math import hypot

from .dialogue77 import Core77, RecallField
from .language78 import SpreadingLanguage


class MeteredField(RecallField):
    def activate(self, contest):
        super().activate(contest)
        contest.language_input = self.prefix


class Core78(Core77):
    event_type = MeteredField
    language_type = SpreadingLanguage
    meter_language = True
    language_change = (0., 0.)

    def _language_delta(self, sid, evidence):
        self.language_change = (0., 0.)
        if (getattr(evidence, "language_input", None) and evidence.receptive
                and self.context_enabled and not self.field.frozen and not self.associative.frozen
                and sid == self.language_sid and self._available(sid)):
            self.language_change = self.language.metered_learn(evidence.language_input)
        return hypot(*self.language_change)

    def dump_internal(self):
        return dict(version=78, base=super().dump_internal())

    def restore_internal(self, data):
        if isinstance(data, dict) and data.get("version") == 78:
            if (set(data) != {"version", "base"} or type(data["base"]) != dict
                    or data["base"].get("version") != 77):
                raise ValueError("invalid V78 snapshot")
            data = data["base"]
        super().restore_internal(data)

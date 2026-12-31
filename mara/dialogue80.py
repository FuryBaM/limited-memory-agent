"""The same input drives activation, local eligibility and plasticity."""
from math import hypot

from .associative import D_ASSOC
from .dialogue70 import QUANTUM
from .dialogue76 import LanguageField
from .dialogue78 import Core78
from .language80 import LocalLanguage
from .metabolism import MetabolicConfig


class LocalField(LanguageField):
    def activate(self, contest):
        super().activate(contest)
        core = self.core60
        core.activity80 = None
        speaker = core.memory.speakers.get(self.sid)
        if (self.sid != core.language_sid or core.locked or
                (speaker and (speaker.locked or speaker.cold))):
            return
        word, support, pulse = core.language.propagate(self.prefix, core.energy, core.spread80)
        contest.pulse80 = pulse
        contest.prediction80 = word, support
        contest.language_input = self.prefix
        contest.search_cost = min(core.energy, QUANTUM*pulse.flux)
        if word and support > contest.activations.get(word, 0.):
            self.sources[word] = "associations80"
            contest.offer(word, support)


class Core80(Core78):
    event_type = LocalField
    language_type = LocalLanguage
    activity80 = None
    # Ablations for diagnostics only.
    spread80 = True
    feedback80 = True

    def __init__(self, *args, metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045), **kw):
        super().__init__(*args, metabolic_energy=metabolic_energy, **kw)
        if not self.memory.room(3, optional=True):
            raise ValueError("insufficient local state budget")
        self.memory.context_slots += 3
        self.memory.check()

    def _language_delta(self, sid, evidence):
        self.language_change = (0., 0.)
        pulse = getattr(evidence, "pulse80", None)
        if (pulse is None or not evidence.receptive or not self.context_enabled
                or self.field.frozen or self.associative.frozen or not self._available(sid)):
            return 0.
        self.language_change, stats = self.language.integrate(
            evidence.language_input, pulse, evidence.prediction80,
            max(0., self.energy-evidence.search_cost), self.metabolism.config, self.feedback80)
        self.activity80 = dict(**stats, flux=pulse.flux, depth=pulse.depth,
                               prediction=evidence.prediction80[0], support=evidence.prediction80[1],
                               packed=hypot(*self.language_change))
        return hypot(*self.language_change, stats["drift"])

    def advance_ns(self, delta):
        super().advance_ns(delta)
        if not self.field.frozen and not self.associative.frozen:
            self.language.fade(delta/1e9)

    def new_session(self, speaker_id):
        trust = super().new_session(speaker_id)
        if speaker_id == self.language_sid:
            self.language.forecast = (0, 0.)
            for c in self.language.contacts.values():
                c.eligibility = 0.
        return trust

    def dump_internal(self):
        return dict(version=80, base=super().dump_internal(), local=self.language.local_state(),
                    cues={sid:list(v) for sid,v in self._last_cue.items() if sid in self.memory.speakers})

    def restore_internal(self, data):
        if isinstance(data, dict) and data.get("version")==80:
            if set(data)!={"version","base","local","cues"} or type(data["base"])!=dict or data["base"].get("version")!=78:
                raise ValueError("invalid V80 snapshot")
            super().restore_internal(data["base"])
            self.language.restore_local(data["local"])
            cues = data["cues"]
            if type(cues)!=dict or not cues.keys() <= self.memory.speakers.keys():
                raise ValueError("invalid cue owners")
            for sid, v in cues.items():
                if (type(v)!=list or len(v)!=D_ASSOC or
                        any(type(x) not in (float, int) or not -1<=x<=1 for x in v)
                        or abs(hypot(*v)-1)>1e-5):
                    raise ValueError("invalid associative cue")
                self._last_cue[sid] = tuple(v)
            return
        if isinstance(data, dict) and data.get("version")==79:
            if set(data)!={"version","base","allocation"} or type(data["base"])!=dict or data["base"].get("version")!=78:
                raise ValueError("invalid V79 snapshot")
            # Validate a legacy snapshot without installing its controller.
            from .allocation79 import Allocation
            Allocation.restore(data["allocation"])
            data = data["base"]
        super().restore_internal(data)

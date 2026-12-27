"""V38 bounded discourse state. No text parsing or speech generation."""
from dataclasses import dataclass, replace
from .contracts import identity, unit
from .semantic import Meaning

TTL = 6


@dataclass(frozen=True, slots=True)
class Frame:
    focus: str = ""
    role: str = ""
    cue: str = ""
    alternatives: tuple = ()
    ttl: int = TTL
    remaining: tuple = ()
    previous: str = ""
    forecast: str = ""
    support: float = 0.
    history: tuple = ()
    emitted: str = ""

    def __post_init__(self):
        unit(self.support)
        if (type(self.history) is not tuple or len(self.history) > 6
                or any(type(event) is not str or len(event) != 34 or event[0] not in "123"
                       or event[1] not in "xa" for event in self.history)
                or type(self.emitted) is not str or (self.emitted and len(self.emitted) != 32)):
            raise ValueError("invalid event history")
        if self.forecast:
            identity(self.forecast)
        if bool(self.forecast) != bool(self.support):
            raise ValueError("invalid forecast")
        if type(self.ttl) is not int or not 1 <= self.ttl <= TTL:
            raise ValueError("invalid working lifetime")
        if not (self.focus or self.role or self.previous) or bool(self.role) != bool(self.cue):
            raise ValueError("incomplete working context")
        if type(self.alternatives) is not tuple or len(self.alternatives) > 4:
            raise ValueError("invalid alternatives")
        for text in (self.focus, self.role, self.cue, self.previous):
            if text != "":
                identity(text)
        if type(self.remaining) is not tuple or len(self.remaining) > 3:
            raise ValueError("invalid continuation")
        if self.remaining and not self.role:
            raise ValueError("continuation without question")
        for text in self.alternatives + self.remaining:
            identity(text)
        if self.alternatives and not self.role:
            raise ValueError("missing question")

    @classmethod
    def load(cls, data):
        if type(data) is not dict or set(data) - {"previous", "forecast", "support", "history", "emitted"} != {"focus", "role", "cue", "alternatives", "ttl", "remaining"}:
            raise ValueError("invalid working context")
        if any(type(data[k]) is not list for k in ("alternatives", "remaining")):
            raise ValueError("invalid choices")
        if "history" in data and type(data["history"]) is not list:
            raise ValueError("invalid history")
        return cls(**{**data, "history": tuple(data.get("history", ())), "alternatives": tuple(data["alternatives"]),
                      "remaining": tuple(data["remaining"])})


@dataclass(frozen=True, slots=True)
class Fragment:
    meaning: Meaning = Meaning()
    introduction: str = ""
    short: str = ""
    question: bool = False
    # Unresolved observation: role, value. No assumed subject.
    relative: tuple = ()


def resolve(fragment, frame):
    if fragment.relative:
        if frame and frame.focus and not frame.role:
            role, value = fragment.relative
            return Meaning(((role, frame.focus, value),), revision=fragment.meaning.revision)
        return Meaning()
    if fragment.short and frame and frame.role:
        value = fragment.short
        if frame.alternatives:
            value = next((x for x in frame.alternatives if x.casefold() == value.casefold()), "")
        elif frame.role.startswith("verb:"):
            value = value.casefold()
        elif not value.istitle():
            return Meaning()
        if value:
            return Meaning(((frame.role, frame.cue, value),), revision=True)
    return fragment.meaning


def prediction(memory, sid, meaning):
    """Mismatch against the strongest competing value, before any write."""
    errors = []
    for role, cue, value in meaning.observations:
        ranking = memory.recall(sid, cue, (role,)).steps[0][2]
        total = sum(score for _, score in ranking)
        errors.append(1 - dict(ranking).get(value, 0.) / max(1., total))
    return max(errors, default=0.)


def gap(recall, path=()):
    if recall.answer or not recall.steps:
        return None
    role, cue, ranking = recall.steps[-1]
    remaining = tuple(path[len(recall.steps):])
    if len(remaining) > 3:
        return None
    return Frame(role=role, cue=cue, remaining=remaining, alternatives=tuple(x for x, _ in ranking[:4]))


def remember(memory, sid, frame):
    memory.working.pop(sid, None)
    if frame is None:
        return False
    speaker = memory.speakers.get(sid)
    if not speaker or speaker.locked or speaker.cold or not memory.room(2, optional=True):
        return False
    memory.working[sid] = frame
    memory.peak = max(memory.peak, memory.used + 1)  # next turn's scratch slot
    memory.check()
    return True


def age(memory):
    for sid, frame in list(memory.working.items()):
        if frame.ttl == 1:
            del memory.working[sid]
        else:
            memory.working[sid] = replace(frame, ttl=frame.ttl - 1)

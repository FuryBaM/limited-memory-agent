"""V39. Attention lives on existing semantic traces, scoped to one speaker."""
from dataclasses import dataclass
from .working import prediction
from .experience import PREFIX


@dataclass(frozen=True)
class Evidence:
    confidence: float
    novelty: float
    uncertainty: float
    pressure: float = 0.

    def utility(self, trust, energy, risk):
        # Information received, information requested and a retrievable answer
        # compete with measured action returns, without selecting an action here.
        value = max(1.6 * self.confidence, self.novelty, .85 * self.uncertainty)
        return value * trust * energy * max(0., 1 - 2*risk)


def assess(memory, sid, fragment, meaning, alias):
    if meaning.roles or fragment.introduction:
        recall = memory.recall(sid, meaning.cue or fragment.introduction, meaning.roles or ("name",))
        return Evidence(recall.confidence, 0., 1 - recall.confidence)
    return Evidence(alias[1], prediction(memory, sid, meaning), 0.)


def subject(row):
    return row.value if row.role in ("name", "holder") else row.cue


def attend(memory, sid, focus):
    for row in memory.rows:
        if row.speaker == sid:
            row.activation = 1. if focus and subject(row) == focus else row.activation * .55


def identify(memory, sid, word):
    """An explicit address can recall a dormant subject. Reject unresolved ties."""
    if not word:
        return "", 0.
    scores = {}
    for row in memory.rows:
        if row.speaker != sid or row.role.startswith((PREFIX, "@next41", "@next42", "@vector43")):
            continue
        name = subject(row)
        if word.casefold() != name.casefold() and not (
                row.role == "name" and word.casefold() == row.cue.casefold()):
            continue
        score = row.strength * (.8 + .2 * row.activation)
        scores[name] = max(scores.get(name, 0.), score)
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    if not ranked or ranked[0][1] < .45 or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < .15):
        return "", 0.
    return ranked[0]


def implicit_subject(memory, sid, frame):
    """Allow a brief aside, but abstain on a tie or a pending new topic."""
    if frame and frame.role:
        return ""
    scores = {}
    for row in memory.rows:
        if row.speaker == sid and not row.role.startswith((PREFIX, "@next41", "@next42", "@vector43")):
            name = subject(row)
            score = row.activation * row.strength
            scores[name] = max(scores.get(name, 0.), score)
    if frame and frame.focus:
        scores[frame.focus] = scores.get(frame.focus, 0.) + .5
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    if not ranked or ranked[0][1] < .40:
        return ""
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < .15:
        return ""
    return ranked[0][0]

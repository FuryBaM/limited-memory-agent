"""Experience to utterance. No action catalogue, template renderer or language model."""
from dataclasses import dataclass, replace
import re
from .core import SocialCore
from .attention import attend, identify, implicit_subject
from .adapter import StructuralInputAdapter
from .contracts import ObservationInput
from .emission import Competition
from .experience import PREFIX, predict
from .experience_ru import parse_experience
from .field import digest
from .fragments_ru import parse, VERB, PRONOUNS
from .semantic import Meaning, Recall
from .working import Frame, gap, remember, resolve

NEXT = "@next41"


class Core41(SocialCore):
    def tick_idle(self, renderer=None):
        # The legacy initiative planner uses preassigned utterance roles.
        return super().tick_idle(initiative=False)

    def hear(self, text, sid="A"):
        return chat41(self, sid, text)

    def outcome(self, sid, token, benefit, harm):
        return self.process(ObservationInput(sid, channel="feedback", action_token=token,
                                             benefit=benefit, harm=harm))


@dataclass(frozen=True)
class Turn:
    text: str
    allowed: bool
    activation: float
    weight: float
    delta: float | None


def understand(memory, sid, frame, text):
    # Input relations describe observations, never what to say.
    meaning = parse_experience(text, frame)
    if meaning is not None:
        return meaning, ""
    if frame and frame.role.startswith(PREFIX):
        frame = None
    phrase = re.sub(r"^(?:а\s+ещ[её]|ещ[её]|также|и|а),?\s+", "", text, flags=re.I)
    fragment = parse(phrase)
    query = re.fullmatch(rf"что (он|она|оно) ({VERB})[?]?", phrase.casefold())
    if query or (fragment.meaning.roles and fragment.meaning.cue.casefold() in PRONOUNS):
        subject = implicit_subject(memory, sid, frame)
        path = ("verb:" + query[2],) if query else fragment.meaning.roles
        return (Meaning(cue=subject, roles=path) if subject else Meaning()), ""
    if fragment.introduction:
        return Meaning(cue=fragment.introduction, roles=("name",)), ""
    if fragment.relative:
        subject = implicit_subject(memory, sid, frame)
        if subject:
            return resolve(fragment, Frame(focus=subject)), ""
        return Meaning(), ""
    focus = identify(memory, sid, fragment.short)[0] if fragment.short else ""
    return resolve(fragment, frame), focus


def chat41(core, sid, text, *, sequence=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected a non-empty utterance")
    text = " ".join(text.split())
    memory = core.associative.semantic
    frame = core.memory.working.get(sid)
    meaning, focus = understand(memory, sid, frame, text)
    cue = digest(text.casefold()) if sequence is None else sequence.cue
    contest = Competition(cue) if sequence is None else sequence.competition()
    recall = Recall()
    if meaning.roles:
        if meaning.roles[0].startswith(PREFIX):
            recall = predict(memory, sid, meaning.cue, meaning.roles[0])
        else:
            recall = memory.recall(sid, meaning.cue, meaning.roles)
        contest.offer(recall.answer, recall.confidence)
    # Open-ended transitions are personal. Do not cross from one person's
    # history to another's, or use our own generated strings as demonstrations.
    previous = frame.previous if frame else ""
    free = not (meaning.observations or meaning.roles or focus)
    if sequence is not None:
        sequence.activate(contest)
    else:
        for row in memory.rows:
            if (row.speaker, row.role, row.cue) == (sid, NEXT, cue):
                contest.offer(row.value, row.strength)
        if free and previous and len(text) <= 128:
            meaning = Meaning(((NEXT, previous, text),))
    obs = ObservationInput(sid, features=StructuralInputAdapter().extract(text))
    learning = sequence is not None and hasattr(sequence, "prepare")
    if learning:
        sequence.prepare(meaning, frame, text, free, contest, recall)
    # V43 settles its own traces once, after the normal social gate.
    decision, _ = core.process_meaning(obs, Meaning() if learning else meaning, attention=contest)
    if contest.receptive:
        if learning:
            sequence.commit(core, decision.trust_level)
        binding = gap(recall, meaning.roles)
        if not free and meaning.observations:
            relation, key, value = meaning.observations[-1]
            current = memory.recall(sid, key, (relation,))
            binding = gap(current)
            if current.answer and not relation.startswith(PREFIX):
                focus = value if relation in ("name", "holder") else key
        elif recall.answer and not meaning.roles[0].startswith(PREFIX):
            relation, key, _ = recall.steps[-1]
            focus = recall.answer if relation in ("name", "holder") else key
        if not core.field.frozen and not core.associative.frozen:
            attend(memory, sid, focus)
        extra = dict(previous=cue)
        if sequence is not None:
            if free and not learning:
                sequence.observe(core, frame, text, decision.trust_level)
            extra = dict(previous=("42:" + cue) if 0 < len(cue) <= 125 else "",
                         forecast=sequence.forecast, support=sequence.support)
        if binding or focus or extra["previous"]:
            binding = replace(binding, **extra) if binding else Frame(focus=focus, **extra)
            remember(core.memory, sid, binding)
    if not decision.allow_speech:
        return Turn("", False, 0., contest.weight, decision.prev_delta)
    return Turn(contest.output, True, contest.activation, contest.weight, decision.prev_delta)

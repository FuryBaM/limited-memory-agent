"""V38. Resolve a turn, assess evidence, then authorize a single speech plan."""
from dataclasses import dataclass
import re
from .articulation import Speech
from .dialogue35 import observe_text
from .dialogue37 import gate, plan_for, realize, transition
from .fragments_ru import parse
from .semantic import Recall
from .working import Frame, gap, prediction, remember, resolve

EXTRA = {"ask_name": "Как зовут?", "ask_holder": "Кто хранитель?", "named": "Имя — {answer}.",
         "predicate": "{subject} {answer}."}


@dataclass(frozen=True, slots=True)
class ContextPlan:
    role: str
    subject: str = ""
    answer: str = ""
    confidence: float = 0.

    def __post_init__(self):
        word = r"[А-Яа-яЁё-]{1,32}"
        if not 0 <= self.confidence <= 1 or self.role not in EXTRA:
            raise ValueError("invalid role")
        if self.role in ("ask_name", "ask_holder"):
            if self.subject or self.answer or self.confidence:
                raise ValueError("private question")
        elif self.role == "named":
            if self.subject or not re.fullmatch(word, self.answer):
                raise ValueError("invalid name")
        elif not re.fullmatch(word, self.subject) or not re.fullmatch(word+" "+word, self.answer):
            raise ValueError("invalid predicate")


def render(plan, adapter):
    if not isinstance(plan, ContextPlan):
        return realize(plan, adapter)
    target = EXTRA[plan.role].format(subject=plan.subject, answer=plan.answer)
    if adapter is None:
        return Speech(target, "local")
    text, copies = adapter.generate(plan)
    allowed = tuple(k for k in ("subject", "answer") if getattr(plan, k))
    if text != target or tuple(copies) not in ((), allowed):
        return Speech(target, "repair")
    return Speech(text, "pointer" if copies else "generated", text, tuple(copies))


def project(decision, recall, core, event):
    if gate(decision) == "reply" and recall.answer and recall.steps:
        role, subject, _ = recall.steps[-1]
        if role == "name":
            return ContextPlan("named", answer=recall.answer, confidence=recall.confidence)
        if role.startswith("verb:"):
            return ContextPlan("predicate", subject, role[5:]+" "+recall.answer, recall.confidence)
    scores = core.field.perception_scores or {}
    return plan_for(decision, recall, event=event, energy=core.energy,
                    warmth=scores.get("p_warmth", 0.), surprise=scores.get("p_surprise", 0.))


def chat38(core, bridge, adapter, sid, text, *, context=True):
    observation = observe_text(core, sid, text, bridge, structural_evidence=True)
    return process_fragment(core, observation, parse(text), adapter, context=context)


def process_fragment(core, observation, fragment, adapter=None, *, context=True, attentive=False):
    """Structured turn interface. No raw utterance or language model required."""
    if observation.channel != "query":
        raise ValueError("use core.process for feedback and passive observations")
    sid = observation.speaker_id
    frame = core.memory.working.get(sid) if context else None
    memory = core.associative.semantic
    if attentive and context and fragment.relative:
        from .attention import implicit_subject
        subject = implicit_subject(memory, sid, frame)
        frame = Frame(focus=subject) if subject else None
    meaning = resolve(fragment, frame)
    attention = None
    alias = ("", 0.)
    if attentive:
        from .attention import assess, attend, identify
        if context and not (frame and frame.role):
            alias = identify(memory, sid, fragment.short)
        attention = assess(memory, sid, fragment, meaning, alias)
    before = [memory.recall(sid, cue, (role,)) for role, cue, _ in meaning.observations]
    error = prediction(memory, sid, meaning)
    decision, recall = core.process_meaning(observation, meaning, contextual=not attentive, attention=attention)
    path = meaning.roles
    event = None
    pending = None
    focus = alias[0]
    speaker = core.memory.speakers.get(sid)
    receptive = (attentive and speaker and not speaker.locked and not speaker.cold
                 and decision.intent != "refuse" and decision.trust_level >= .5)
    if gate(decision) == "reply" or receptive:
        event = transition(memory, sid, meaning.observations, before, recall.surprise)
        if fragment.introduction:
            recall = memory.recall(sid, fragment.introduction, ("name",))
            focus = recall.answer or ""
        elif meaning.observations and len(meaning.observations) == 1:
            role, cue, value = meaning.observations[0]
            current = memory.recall(sid, cue, (role,))
            if event == "conflict":
                pending = gap(current)
            elif current.answer == value:
                if frame and frame.alternatives and fragment.short:
                    event = "revised"
                focus = value if role in ("name", "holder") else cue
                if frame and frame.remaining and fragment.short:
                    # Resume only after the missing link was actually confirmed.
                    path = frame.remaining
                    recall = memory.recall(sid, value, path)
        elif fragment.relative or (fragment.question and not meaning.roles):
            event = "unknown"
        if recall.steps:
            pending = gap(recall, path)
            if recall.answer:
                role, cue, _ = recall.steps[-1]
                focus = recall.answer if role in ("holder", "name") else cue
    if attentive and (alias[0] or (fragment.introduction and recall.answer)):
        # A familiar assertion activates a referent without requesting disclosure.
        event, recall = "familiar", Recall()
    plan = project(decision, recall, core, event)
    if plan and plan.role == "curious" and pending:
        question = {"name": "ask_name", "holder": "ask_holder"}.get(pending.role)
        if question:
            plan = ContextPlan(question)
    if attentive and context and receptive:
        # A missing binding is useful for comprehension even if no question
        # was spoken. Never store a guessed answer as an observation.
        if not core.field.frozen and not core.associative.frozen:
            attend(memory, sid, focus)
        binding = pending or (Frame(focus=focus) if focus else None)
        if binding and not remember(core.memory, sid, binding) and pending and gate(decision) == "reply":
            plan = project(decision, Recall(), core, "unknown")
    # V38 only retained a missing slot after a spoken question.
    elif context and plan and gate(decision) == "reply":
        if pending and plan.role in ("ask_name", "ask_holder", "curious", "conflict"):
            if not remember(core.memory, sid, pending):
                plan = project(decision, Recall(), core, "unknown")
        elif focus:
            remember(core.memory, sid, Frame(focus=focus))
    try:
        speech = render(plan, adapter)
    except Exception:
        if not attentive:
            core.memory.working.pop(sid, None)
        raise
    if speech.text:
        core.record_speech(sid, core.build_speech_plan(sid, decision), speech.text)
    return decision, plan, speech, error if gate(decision) == "reply" else None

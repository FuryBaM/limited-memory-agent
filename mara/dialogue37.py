"""V37 policy boundary. Only a frozen, validated ThoughtPlan crosses into speech."""
from dataclasses import dataclass
import re

from .articulation import Speech, make_plan
from .dialogue35 import think
from .meaning_ru import extract_meaning


# Closed realization vocabulary. Only two roles have access to named slots.
FORMS = {
    "city": ("Город, где живёт {subject}, — {answer}.",),
    "holder": ("Хранитель — {answer}.",),
    "linked": ("Теперь вижу связь.", "Связь понятна."),
    "learned": ("Запомнила.", "Теперь знаю."),
    "familiar": ("Да, помню.", "Я это помню."),
    "revised": ("Запомнила изменение.", "Обновила запись."),
    "conflict": ("Какой вариант верный?", "Можешь уточнить?"),
    "curious": ("Пока не знаю. Расскажешь?", "Расскажешь подробнее?"),
    "unknown": ("Пока не знаю.", "Не знаю."),
    "warm": ("Мне приятно.", "Спасибо."),
    "surprised": ("Неожиданно.", "Вот это да."),
    "listen": ("Слушаю.", "Я слушаю."),
    "refuse": ("Я не буду этого делать.", "Нет, я отказываюсь."),
    "pushback": ("Не дави на меня.", "Давай без давления."),
    "brush_off": ("Давай позже.", "Сейчас не хочу."),
    "probe": ("Можешь уточнить?", "Что ты имеешь в виду?"),
}
ROLES = tuple(FORMS)
SLOTS = {"city": ("subject", "answer"), "holder": ("answer",)}


@dataclass(frozen=True, slots=True)
class ThoughtPlan:
    role: str
    subject: str = ""
    answer: str = ""
    confidence: float = 0.

    def __post_init__(self):
        if self.role not in FORMS or not 0 <= self.confidence <= 1:
            raise ValueError("invalid plan")
        if self.role not in SLOTS and self.confidence:
            raise ValueError("non-factual plan carries private confidence")
        for key in ("subject", "answer"):
            value = getattr(self, key)
            if key in SLOTS.get(self.role, ()):
                if not re.fullmatch("[А-Яа-яЁё-]{1,32}", value):
                    raise ValueError("invalid entity")
            elif value != "":
                raise ValueError("unauthorized slot")


def gate(decision):
    if not decision.allow_speech or decision.mode not in ("ACT", "PROBE"):
        return None
    if decision.intent in ("refuse", "pushback", "brush_off", "unknown", "probe"):
        return decision.intent
    if decision.mode == "ACT" and decision.intent == "reply":
        return "reply"
    return None


def plan_for(decision, recall, *, event=None, energy=0., warmth=0., surprise=0.):
    permission = gate(decision)
    if permission != "reply":
        return ThoughtPlan(permission) if permission else None
    fact = make_plan(recall)
    if fact:
        return ThoughtPlan(fact.role, fact.subject if fact.role == "city" else "",
                           fact.answer, fact.confidence)
    if recall.steps:
        if recall.steps[-1][2]:
            return ThoughtPlan("conflict")
        return ThoughtPlan("curious" if energy > .35 and decision.trust_level >= .6 else "unknown")
    if event in ("linked", "learned", "familiar", "revised", "conflict", "unknown"):
        return ThoughtPlan(event)
    if warmth >= .6:
        return ThoughtPlan("warm")
    if surprise >= .65:
        return ThoughtPlan("surprised")
    return ThoughtPlan("listen")


def realize(plan, adapter=None):
    if plan is None:
        return Speech("", "closed")
    forms = tuple(f.format(subject=plan.subject, answer=plan.answer) for f in FORMS[plan.role])
    if adapter is None:
        return Speech(forms[0], "local")
    text, copies = adapter.generate(plan)
    if text in forms and tuple(copies) in ((), SLOTS.get(plan.role, ())):
        return Speech(text, "pointer" if copies else "generated", text, tuple(copies))
    # Never return rejected tokens, even in diagnostics or chat history.
    return Speech(forms[0], "repair")


def transition(memory, sid, observations, before, surprise):
    if not observations:
        return None
    revised = False
    for (role, cue, value), old in zip(observations, before):
        current = memory.recall(sid, cue, (role,))
        if current.answer != value:
            return "conflict" if current.steps[0][2] else "unknown"
        revised |= old.answer is not None and old.answer != value
    if revised:
        return "revised"
    if surprise < .4:
        return "familiar"
    if any(role == "holder" and memory.recall(sid, value, ("city",)).answer
           for role, _, value in observations):
        return "linked"
    return "learned"


def chat37(core, bridge, adapter, sid, text):
    meaning = extract_meaning(text)
    memory = core.associative.semantic
    before = [memory.recall(sid, cue, (role,)) for role, cue, _ in meaning.observations]
    decision, recall = think(core, sid, text, bridge, structural_evidence=True)
    event = None
    if gate(decision) == "reply":
        event = transition(memory, sid, meaning.observations, before, recall.surprise)
        if not event and not meaning.roles and "?" in text:
            event = "unknown"
    scores = (core.field.perception_scores or {}) if bridge else {}
    plan = plan_for(decision, recall, event=event, energy=core.energy,
                    warmth=scores.get("p_warmth", 0.), surprise=scores.get("p_surprise", 0.))
    speech = realize(plan, adapter)
    if speech.text:
        core.record_speech(sid, core.build_speech_plan(sid, decision), speech.text)
    return decision, plan, speech

"""V36. Read-only semantic plan and an auditable, closed factual speech channel."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Plan:
    role: str
    subject: str
    answer: str
    confidence: float


def make_plan(recall):
    if not recall.answer or not recall.steps:
        return None
    role, subject, ranking = recall.steps[-1]
    if role not in ("city", "holder") or not ranking or ranking[0][0] != recall.answer:
        return None
    return Plan(role, subject, recall.answer, recall.confidence)


def accepted(plan, text):
    """Only complete realizations. Substring checks admit negation and wrong subjects."""
    def normalize(s):
        return " ".join(s.casefold().replace("ё", "е").split()).removesuffix(".")
    forms = [plan.answer]
    if plan.role == "city":
        forms += [f"Город, где живёт {plan.subject}, — {plan.answer}",
                  f"Город — {plan.answer}"]
    elif plan.role == "holder":
        forms += [f"Хранитель — {plan.answer}", f"Это {plan.answer}"]
    return normalize(text) in {normalize(form) for form in forms}


@dataclass(frozen=True)
class Speech:
    text: str
    source: str
    candidate: str = ""
    copies: tuple = ()


def articulate(decision, recall, adapter=None):
    if not decision.allow_speech or decision.mode in ("SILENCE", "QUARANTINE"):
        return Speech("", "closed")
    if decision.mode != "ACT" or decision.intent != "reply":
        return Speech("", "other_intent")
    plan = make_plan(recall)
    if plan is None:
        return Speech("", "no_recall")
    if not re.fullmatch(r"[А-Яа-яЁё-]{1,32}", plan.answer):
        return Speech("", "invalid_entity")
    if adapter is None:
        return Speech(plan.answer + ".", "copy_only")
    candidate, copies = adapter.generate(plan)
    if accepted(plan, candidate):
        return Speech(candidate, "pointer" if copies else "generated", candidate, copies)
    return Speech(plan.answer + ".", "repair", candidate, copies)


def chat36(core, bridge, adapter, sid, text, history):
    from .dialogue35 import think, speak
    decision, recall = think(core, sid, text, bridge)
    speech = articulate(decision, recall, adapter)
    # Unsupported topics follow V35. A recognized question with no evidence
    # must not reach unconstrained factual generation.
    if decision.intent != "reply" or decision.mode != "ACT":
        from .dialogue37 import gate, realize, ThoughtPlan
        role = gate(decision)
        speech = realize(ThoughtPlan(role) if role else None)
    elif decision.allow_speech and not recall.steps:
        speech = Speech(speak(core, sid, text, bridge, decision, recall, history,
                              grounded=False), "dialogue")
    if speech.text:
        core.record_speech(sid, core.build_speech_plan(sid, decision), speech.text)
        history.append((text, speech.text))
        del history[:-2]
    return decision, recall, speech

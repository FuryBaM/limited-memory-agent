"""V40 dialogue. One observation per turn; answer spans never reach a denied plan."""
from dataclasses import dataclass
from .articulation import Speech
from .attention import Evidence, attend
from .dialogue35 import observe_text
from .dialogue37 import gate, plan_for, realize, transition
from .dialogue39 import chat39
from .experience import PREFIX, predict
from .experience_ru import parse_experience
from .semantic import Recall
from .working import gap, prediction, remember


@dataclass(frozen=True)
class Span:
    answer: str
    confidence: float
    role: str = "recall"


def chat40(core, bridge, adapter, sid, text):
    frame = core.memory.working.get(sid)
    meaning = parse_experience(text, frame)
    if meaning is None:
        if frame and frame.role.startswith(PREFIX):
            core.memory.working.pop(sid, None)
        return chat39(core, bridge, adapter, sid, text)
    obs = observe_text(core, sid, text, bridge, structural_evidence=True)
    memory = core.associative.semantic
    before = [memory.recall(sid, c, (r,)) for r, c, _ in meaning.observations]
    error = prediction(memory, sid, meaning) if meaning.observations else None
    recall = predict(memory, sid, meaning.cue, meaning.roles[0]) if meaning.roles else Recall()
    evidence = Evidence(recall.confidence, error or 0., (1 - recall.confidence) if meaning.roles else 0.)
    decision, result = core.process_meaning(obs, meaning, attention=evidence)
    speaker = core.memory.speakers.get(sid)
    if speaker and not speaker.locked and not core.field.frozen and not core.associative.frozen:
        attend(memory, sid, "")
    event = transition(memory, sid, meaning.observations, before, result.surprise)
    plan, speech = express(core, sid, decision, recall, meaning, event, adapter)
    if speech.text:
        core.record_speech(sid, core.build_speech_plan(sid, decision), speech.text)
    return decision, plan, speech, error if gate(decision) == "reply" else None


def express(core, sid, decision, recall, meaning, event, adapter):
    if gate(decision) == "reply" and recall.answer:
        plan = Span(recall.answer, recall.confidence)
        return plan, Speech(plan.answer + ".", "memory_copy", copies=("answer",))
    memory = core.associative.semantic
    pending = gap(recall)
    if event == "conflict" and meaning.observations:
        role, cue, _ = meaning.observations[0]
        pending = gap(memory.recall(sid, cue, (role,)))
    plan = plan_for(decision, recall, event=event or "unknown", energy=core.energy)
    if pending and plan and plan.role in ("curious", "conflict"):
        if not remember(core.memory, sid, pending):
            plan = plan_for(decision, Recall(), event="unknown")
    return plan, realize(plan, adapter)

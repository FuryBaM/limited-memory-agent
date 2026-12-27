"""V35 session. Speech is optional and never writes the semantic answer."""
from . import SocialCore, ObservationInput, MetabolicConfig, perception_to_features
from .adapter import StructuralInputAdapter
from .meaning_ru import extract_meaning
from .thought import build_drive_thought_packet


def fresh35():
    # More recovery between messages, while retaining the cost of novelty.
    return SocialCore(seed=42, backend="py", regen=.12,
                      metabolic_energy=MetabolicConfig(enabled=True, delta_w_scale=.045))


def observe_text(core, sid, text, bridge=None, *, structural_evidence=False):
    if bridge is None:
        features = StructuralInputAdapter().extract(text)
    else:
        features = perception_to_features(bridge.perceive(text), text,
                                          prev_vec=core.field.perception_vec)
        if structural_evidence:
            # Preserve explicitly asserted pressure when neural perception misses it.
            from .context import contextual_features
            syntax = contextual_features(StructuralInputAdapter().extract(text))
            for axis in ("pressure", "coercion"):
                if axis in syntax:
                    features[axis] = syntax[axis]
    return ObservationInput(sid, features=features)


def think(core, sid, text, bridge=None, *, structural_evidence=False):
    observation = observe_text(core, sid, text, bridge, structural_evidence=structural_evidence)
    return core.process_meaning(observation, extract_meaning(text))


def speak(core, sid, text, bridge, decision, recall, history=(), *, grounded=True):
    if not decision.allow_speech or bridge is None:
        return ""
    packet = build_drive_thought_packet(core, sid, decision)
    if grounded and recall.answer and decision.intent == "reply":
        text = f"Воспоминание: {recall.answer}. Вопрос: {text}"
    return bridge.generate(packet, text, history=history, temperature=0)


def chat(core, bridge, sid, text, history):
    decision, recall = think(core, sid, text, bridge)
    reply = speak(core, sid, text, bridge, decision, recall, history)
    if reply:
        core.record_speech(sid, core.build_speech_plan(sid, decision), reply)
        history.append((text, reply))
        del history[:-2]
    return decision, recall, reply

from .synaptic import SynapticTokenLayer
from .slots import BrainScale, scale_brain
from .tensor_backend import Backend, Tensor
from .tactics import SpeakerTactics
from .idle import IdleResult
from .regulation import SelfRegulation
from .lexicon import AssociativeLexicon
from .field import PlasticField
from .contracts import ObservationInput, BrocaImpulse, SelfReport, SpeechPlan
from .habits import SpeechHabits
from .core import SocialCore
from .broca import render
from .frames import BrocaFrames
from .report import render_self_report
from .associative import AssociativeMemoryLayer, AssociativeRecall, D_ASSOC
from .metabolism import MetabolicConfig, MetabolicPlasticity, MetabolicReport
from .sleep import SleepEpisode, SleepReplayBuffer, SleepReport
from .perception import (
    D_PERCEPTION,
    PERCEPTION_LABELS,
    PerceivedThought,
    perception_to_features,
)
from .thought import (
    BRAIN_TYPE_ASSOC,
    BRAIN_TYPE_POLICY,
    BRAIN_TYPE_STATE,
    BRAIN_TYPE_SYN_HOT,
    BRAIN_TYPE_SYN_INPUT,
    BrainThoughtPacket,
    D_BRAIN_TOKEN,
    D_THOUGHT,
    DriveThoughtPacket,
    MAX_ASSOC_TOKENS,
    MAX_BRAIN_TOKENS,
    MAX_V31_TOKENS,
    ThoughtPacket,
    build_brain_thought_packet,
    build_drive_thought_packet,
    build_thought_packet,
    build_thought_vector,
)


def respond(core, packet, renderer=None):
    obs = ObservationInput(**packet) if isinstance(packet, dict) else packet
    decision = core.process(obs)
    if not decision.allow_speech:
        return decision, ''
    if renderer is not None and renderer is not render and 'surprise_band' not in obs.features:
        # Pre-V16 custom callbacks retain their original four-argument API.
        return decision, renderer(decision.intent, decision.tone, tuple(decision.reason_nodes),
                                  tuple(decision.counterfactuals))
    plan = core.build_speech_plan(obs.speaker_id, decision)
    text = (renderer or render)(plan)
    if text and (renderer is None or renderer is render):
        core.record_speech(obs.speaker_id, plan, text)
    return decision, text

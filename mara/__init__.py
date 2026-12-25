from .contracts import ObservationInput, BrocaImpulse
from .core import SocialCore
from .broca import render


def respond(core, packet, renderer=render):
    decision = core.process(packet)
    text = renderer(decision.intent,decision.tone) if decision.allow_speech else ''
    return decision,text

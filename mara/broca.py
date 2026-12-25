"""Pure realization of a detached plan. No text corpus or policy access."""
from .contracts import SpeechPlan

SLOT = '[X]'
GESTURE = {'engage': '?', 'initiate': '?', 'probe': '?', 'unknown': '?',
           'pushback': '!', 'refuse': '.', 'brush_off': '…'}


def anchors(plan):
    return tuple(dict.fromkeys(t for t in (plan.salient_token, *plan.anchors)
                               if isinstance(t, str) and t.isalpha() and len(t) <= 32))[:2]


def realize(pattern, punct, words):
    source = iter(words)
    body = ' '.join(next(source) if part == SLOT else part for part in pattern)
    return body[:1].upper() + body[1:] + punct


def render(plan: SpeechPlan) -> str:
    words = anchors(plan)
    frame = plan.frame
    limit = {'low': 2, 'mid': 4, 'high': 7}[plan.energy_band]
    if frame and len(frame.pattern) <= limit and frame.pattern.count(SLOT) <= len(words):
        return realize(frame.pattern, frame.punct, words)
    return realize(words[:1], GESTURE[plan.action], ())

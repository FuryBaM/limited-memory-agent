"""Pure realization of a detached plan. No text corpus or policy access."""
from .contracts import SpeechPlan
from .lexicon import is_word

SLOT = '[X]'
BAND_LIMIT = {'low': 6, 'mid': 10, 'high': 14}
GESTURE = {'engage': '?', 'initiate': '?', 'probe': '?', 'unknown': '?',
           'pushback': '!', 'refuse': '.', 'brush_off': '…'}


def anchors(plan):
    return tuple(dict.fromkeys(t for t in (plan.salient_token, *plan.anchors)
                               if is_word(t)))[:2]


def realize(pattern, punct, words):
    source = iter(words)
    body = ' '.join(next(source) if part == SLOT else part for part in pattern)
    return body[:1].upper() + body[1:] + punct


def render(plan: SpeechPlan) -> str:
    frame = plan.frame
    words = frame.tokens if (frame and frame.tokens) else anchors(plan)
    limit = BAND_LIMIT[plan.energy_band]
    if frame and len(frame.pattern) <= limit and frame.pattern.count(SLOT) <= len(words):
        return realize(frame.pattern, frame.punct, words)
    fallback = anchors(plan)
    return realize(fallback[:1], GESTURE[plan.action], ())

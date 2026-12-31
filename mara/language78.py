"""Bounded spreading over shared context sketches, including adjacent spans."""
import ctypes as C
from functools import lru_cache
from math import sqrt

from .language77 import AssociativeLanguage, key
from .tensor_backend import library


@lru_cache
def delta_function():
    fn = library().mara_delta78
    fn.argtypes = [C.c_char_p, C.POINTER(C.c_uint8), C.c_int]
    fn.restype = C.c_int
    return fn


def displacement(before, after):
    if len(before) != len(after):
        raise ValueError("mismatched packed layers")
    squared = delta_function()(before, after, len(after))
    if squared < 0:
        raise ValueError("invalid packed layer")
    # One unit is the L2 displacement of a full 32-lane chunk from 0 to 15.
    return sqrt(squared / 32) / 15


class SpreadingLanguage(AssociativeLanguage):
    trace_capacity = 24
    hops = 3

    def metered_learn(self, text):
        local, context = bytes(self.weights), bytes(self.context)
        self.learn(text)
        return displacement(local, self.weights), displacement(context, self.context)

    def observe_spans(self, words):
        # A two-word span with both flanks shares its outside context with
        # a single word. Share the trace budget and eviction rule.
        for i in range(1, len(words)-2):
            neighbors = words[max(0, i-3):i] + words[i+2:i+5]
            self._observe(key(" ".join(words[i:i+2])), [key(w) for w in neighbors])

    def _expand(self, focus):
        # Maximum product paths: cycles cannot increase an activation.
        best = {focus: 1.}
        frontier = best.copy()
        for _ in range(self.hops):
            next_wave = {}
            for start, strength in frontier.items():
                for dest, gain in super()._expand(start):
                    value = strength * gain
                    if value > best.get(dest, 0.):
                        next_wave[dest] = best[dest] = value
            frontier = next_wave
            if not frontier:
                break
        del best[focus]
        return best.items()

    def features(self, words, bridge=False):
        if not bridge:
            return super().features(words, False)
        return super().features(self.groups(words), True)

    def familiar_span(self, address):
        return address in self.traces

    def groups(self, words):
        # Collapse a familiar span before pairing it with outside cues.
        # Otherwise its two halves vote together for the original example.
        groups = []
        i = 0
        while i < len(words):
            span = " ".join(words[i:i+2])
            if i+1 < len(words) and self.familiar_span(key(span)):
                groups.append(span)
                i += 2
            else:
                groups.append(words[i])
                i += 1
        return groups

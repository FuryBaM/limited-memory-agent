"""Bounded associations learned exclusively from settled turn traces."""
from .slots import columnar, Columns, Rows
from dataclasses import dataclass
import re
from types import MappingProxyType

CAPACITY = 500
MAX_TOKENS = 32
WORD = re.compile(r'[^\W_]{3,64}')
TOKEN = re.compile(r'[^\W_]+(?:-[^\W_]+)*')
ALPHA_WORD = re.compile(r'[^\W\d_]+(?:-[^\W\d_]+)*')
BANDS = ('negative', 'neutral', 'positive')


def is_word(token, max_len=32):
    return type(token) is str and 1 <= len(token) <= max_len and bool(ALPHA_WORD.fullmatch(token))


def tokenize(text):
    seen = {}
    for match in TOKEN.finditer(text.lower()):
        token = match.group()
        if 3 <= len(token) <= 64:
            seen[token] = None
            if len(seen) == MAX_TOKENS:
                break
    return list(seen)


def valid_token(token):
    return type(token) is str and 3 <= len(token) <= 64 and bool(TOKEN.fullmatch(token)) and token == token.lower()


def read_tokens(features):
    tokens = features.get('tokens', ())
    if (type(tokens) not in (list, tuple) or len(tokens) > MAX_TOKENS
            or not all(map(valid_token, tokens))):
        raise ValueError('invalid tokens')
    return tuple(dict.fromkeys(tokens))


@columnar
@dataclass(slots=True)
class Association:
    expected_delta: float = 0.
    variance: float = 0.
    consistency: float = 0.
    heat: float = 0.
    hits: int = 0
    signed_hits: int = 0

    def observe(self, delta):
        self.hits += 1
        rate = max(.12, 1 / self.hits)
        diff = delta - self.expected_delta
        # Zero or a smaller loss cannot wash out prior negative evidence.
        if delta > 0 or diff < 0:
            self.expected_delta += rate * diff
        self.variance = (1-rate) * (self.variance + rate * diff**2)
        sign = (delta > 0) - (delta < 0)
        if sign:
            self.signed_hits += 1
            self.consistency += max(.12, 1 / self.signed_hits) * (sign - self.consistency)
        self.heat = min(100., self.heat + 1.)

    def evidence(self):
        if (self.signed_hits < 4 or abs(self.consistency) < .65
                or self.expected_delta * self.consistency <= 0):
            return 0.
        return self.consistency * min(1., self.heat / 3.) * min(1., abs(self.expected_delta) / .02)


class AssociativeLexicon:
    capacity = CAPACITY

    def __init__(self):
        self.synaptic = None
        self.capacity = CAPACITY
        self._entries = Rows(Columns(Association, self.capacity))

    def __len__(self):
        return len(self._entries)

    @property
    def entries(self):
        return MappingProxyType(self._entries)

    def tick(self):
        self._entries.store.tick(.995)

    def evict(self, token):
        if token in self._entries:
            del self._entries[token]

    def scalar(self, token):
        """Live signed valence and LTP/LTD gain. V23 expected_delta stays exact."""
        layer = self.synaptic
        i = layer.slots[token]
        return layer.plastic.data[i*layer.d_plast],layer.gain.data[i]

    def settle(self, tokens, delta, context=None):
        tokens = tuple(tokens)
        layer = self.synaptic
        if layer and tokens:
            for token in tokens:
                layer.alloc(token)
            ids = [layer.slots[t] for t in tokens if t in layer.slots]
            layer.update(ids,context if context is not None else [1.]+[0.]*(layer.d_plast-1),delta)

        for token in tokens:
            if layer and token not in layer.slots:
                continue
            if token not in self._entries:
                if len(self) == self.capacity:
                    victim = self._entries.coldest()
                    del self._entries[victim]
                self._entries[token] = Association()
            self._entries[token].observe(delta)

    def score(self, tokens):
        votes = []
        for token in tokens:
            entry = self._entries.get(token)
            if entry and (v := entry.evidence()):
                valence,gain = self.scalar(token) if self.synaptic else (0.,1.)
                votes.append((v,gain*(1+abs(valence))))
        if not votes:
            return 0.
        # Keep the V23 denominator: unseen words dilute the observed votes.
        return (sum(v*w for v,w in votes)/sum(w for _,w in votes)
                * len(votes)/len(tokens))

    def top(self, sign):
        hot = [(t, e) for t, e in self._entries.items() if sign * e.evidence() >= .25]
        hot.sort(key=lambda pair: (-pair[1].heat, pair[0]))
        return tuple(t for t, _ in hot[:5])


def assoc_band(score):
    return 'negative' if score <= -.25 else 'positive' if score >= .25 else 'neutral'


def salient(entries, tokens, action, band):
    words = [t for t in tokens if is_word(t)]
    if action != 'engage' and band != 'negative':
        return None
    sign = 1 if action == 'engage' else -1
    learned = [t for t in words if t in entries and sign * entries[t].evidence() >= .25]
    if learned:
        return max(learned, key=lambda t: (entries[t].heat, len(t)))
    if action == 'engage':
        rare = [t for t in words if t not in entries or entries[t].hits <= 1]
        return max(rare, key=len, default=None)
    return None

"""Bounded acquisition of short constructions, separate from dialogue policy."""
from collections import Counter
from .slots import columnar, Columns, Rows
from dataclasses import asdict, dataclass, field
from hashlib import blake2b
from io import StringIO
from math import isfinite, log1p
from random import Random
import re
from types import MappingProxyType

from .broca import SLOT, anchors, realize
from .contracts import FrameChoice, SpeechPlan

ACTIONS = ('engage', 'refuse', 'pushback', 'brush_off', 'initiate')
SIGNS = ('.', '?', '!', '…')
LIMIT = 512
WORD = re.compile(r'[^\W\d_]+')
BREAK = re.compile(r'([^.!?…\r\n]+)([.!?…]*)')


def phrases(text):
    for match in BREAK.finditer(text):
        words = tuple(WORD.findall(match[1].casefold()))
        if 2 <= len(words) <= 7 and all(len(w) <= 64 for w in words):
            yield words, '…' if match[2].startswith('...') else match[2][:1] or '.'


def fingerprint(value):
    return int.from_bytes(blake2b(repr(value).encode(), digest_size=8).digest(), 'big')


@dataclass(frozen=True)
class IngestReport:
    processed: int
    accepted: int
    pruned: int
    retained: int


@columnar
@dataclass(slots=True)
class Frame:
    actions = ACTIONS
    frame_id: str
    pattern: tuple[str, ...]
    punct: str
    corpus_freq: int = 1
    action_scores: dict = field(default_factory=lambda: dict.fromkeys(ACTIONS, 0.))
    heat: float = 0.
    uses: int = 0
    tried: int = 0

    @property
    def length_band(self):
        return 'short' if len(self.pattern) <= 2 else 'mid' if len(self.pattern) <= 4 else 'long'

    def utility(self):
        return self.heat + max(self.action_scores.values()) + .01 * log1p(self.corpus_freq)


class BrocaFrames:
    capacity = LIMIT

    def __init__(self):
        self.capacity = LIMIT
        self._frames = Rows(Columns(Frame, self.capacity))
        self._index = {}
        self.serial = 0
        self.frozen = False
        # Fixed numeric cells only. No raw conversation fragments or book words.
        self.stats = [0] * 256

    def __len__(self):
        return len(self._frames)

    @property
    def entries(self):
        return MappingProxyType(self._frames)

    def openers(self):
        return tuple(dict.fromkeys(f.pattern[0] for f in self._frames.values()
                                   if f.pattern[0] != SLOT))

    def supports(self):
        counts = Counter()
        for f in self._frames.values():
            for w in f.pattern:
                if w != SLOT:
                    counts[w] += f.corpus_freq
        return counts

    def _add(self, pattern, punct):
        key = pattern, punct
        if key in self._index:
            self._frames[self._index[key]].corpus_freq += 1
            return 0
        full = len(self) == self.capacity
        if full:
            victim = min(self._frames.values(), key=Frame.utility)
            del self._frames[victim.frame_id]
            del self._index[victim.pattern, victim.punct]
        # A reintroduced pattern cannot inherit an evicted turn's credit.
        self.serial += 1
        fid = f'{self.serial:x}'
        self._frames[fid] = Frame(fid, pattern, punct)
        self._index[key] = fid
        return int(full)

    @staticmethod
    def _pattern(words, supports, frequent):
        pattern = tuple(w if w in supports else SLOT for w in words)
        n = pattern.count(SLOT)
        if (0 < n <= 2 and n < len(pattern)) or (not n and frequent and len(words) <= 2):
            return pattern

    def ingest_text(self, text: str) -> IngestReport:
        return self.ingest_stream(StringIO(text))

    def ingest_stream(self, stream):
        # Bounded candidate counts. Dropping a candidate underestimates its
        # frequency; no rare word can be elevated by somebody else's count.
        counts, diversity, pairs = Counter(), {}, Counter()
        total = accepted = pruned = 0
        for line in stream:
            for words, punct in phrases(line):
                total += 1
                for word in dict.fromkeys(words):
                    if len(word) > 6:
                        continue
                    if word not in counts and len(counts) == 256:
                        victim = min(counts, key=counts.get)
                        del counts[victim], diversity[victim]
                    counts[word] += 1
                    i = words.index(word)
                    context = words[max(0,i-1):i] + words[i+1:i+2]
                    diversity.setdefault(word, set())
                    if len(diversity[word]) < 3:
                        diversity[word].add(context)
                if len(words) == 2:
                    key = words, punct
                    if key not in pairs and len(pairs) == 256:
                        del pairs[min(pairs, key=pairs.get)]
                    pairs[key] += 1
        support = [w for w,n in counts.most_common() if n >= 8 and len(diversity[w]) >= 2][:64]
        stream.seek(0)
        for line in stream:
            for words, punct in phrases(line):
                pattern = self._pattern(words, support, pairs[words, punct] >= 16)
                if pattern:
                    accepted += 1
                    pruned += self._add(pattern, punct)
        return IngestReport(total, accepted, pruned, len(self))

    def hear(self, samples):
        if self.frozen:
            return
        if type(samples) not in (list, tuple):
            return
        for item in samples[:16]:
            if type(item) not in (tuple, list) or len(item) != 2:
                continue
            words, punct = item
            if (type(words) not in (tuple, list) or not 2 <= len(words) <= 7 or punct not in SIGNS
                    or not all(type(w) is str and w.isalpha() and len(w) <= 64 and w == w.casefold()
                               for w in words)):
                continue
            words = tuple(words)
            supports = set()
            for w in dict.fromkeys(words):
                if len(w) > 6:
                    continue
                # A 64-bit tag, saturating count and context bitmap per cell.
                tag = fingerprint(w)
                idx = tag % len(self.stats)
                cell = self.stats[idx]
                if cell >> 24 != tag:
                    cell = tag << 24
                count = min(255, ((cell >> 16) & 255) + 1)
                mask = (cell & 65535) | (1 << (fingerprint(words) % 16))
                self.stats[idx] = (tag << 24) | (count << 16) | mask
                if count >= 8 and mask.bit_count() >= 3:
                    supports.add(w)
            pattern = self._pattern(words, supports, False)
            if pattern:
                self._add(pattern, punct)

    def select(self, plan: SpeechPlan) -> FrameChoice | None:
        if plan.action not in ACTIONS or not self:
            return None
        words = anchors(plan)
        limit = {'low': 2, 'mid': 4, 'high': 7}[plan.energy_band]
        rng = Random(plan.variant)
        choices = []
        for f in self._frames.values():
            if len(f.pattern) > limit or f.pattern.count(SLOT) > len(words):
                continue
            fresh = realize(f.pattern, f.punct, words) not in plan.recent_replies
            rhythm = {'short': len(f.pattern) <= 2, 'pause': f.punct == '…',
                      'question': f.punct == '?'}.get(plan.rhythm, False)
            score = (f.action_scores[plan.action] + .02*min(f.heat, 2.)
                     + .025*rhythm + .04*(plan.opener == f.pattern[0]) + rng.random()*.03)
            choices.append((fresh, score, f))
        if not choices:
            return None
        if any(c[0] for c in choices):
            choices = [c for c in choices if c[0]]
        if rng.random() < .1:
            bit = 1 << ACTIONS.index(plan.action)
            untried = [c for c in choices if not c[2].tried & bit]
            chosen = rng.choice(untried or choices)[2]
        else:
            chosen = max(choices, key=lambda c:c[1])[2]
        return FrameChoice(chosen.frame_id, chosen.pattern, chosen.punct)

    def spoken(self, choice, action):
        if not self.frozen and choice and choice.frame_id in self._frames:
            f = self._frames[choice.frame_id]
            f.uses += 1
            f.tried |= 1 << ACTIONS.index(action)
            return f.frame_id

    def tick(self):
        if not self.frozen:
            self._frames.store.tick(.995)

    def settle(self, frame_id, action, delta):
        f = self._frames.get(frame_id)
        if self.frozen or f is None or not delta:
            return
        f.action_scores[action] += .25*(delta - f.action_scores[action])
        f.heat = min(20., f.heat + delta) if delta > 0 else f.heat * .65

    def dump(self):
        return dict(version=22, serial=self.serial, frozen=self.frozen, stats=self.stats.copy(),
                    frames=[asdict(f) for f in self._frames.values()])

    def restore(self, data):
        def check(ok):
            if not ok:
                raise ValueError('invalid BrocaFrames')
        def integer(n, maximum=2**63-1):
            return type(n) is int and 0 <= n <= maximum
        def number(x, lo, hi):
            return type(x) in (int,float) and isfinite(x) and lo <= x <= hi
        check(type(data) is dict and set(data) == {'version','serial','frozen','stats','frames'})
        check(integer(data['version']) and data['version'] == 22 and integer(data['serial']))
        check(type(data['frozen']) is bool and type(data['frames']) is list and len(data['frames']) <= self.capacity)
        check(type(data['stats']) is list and len(data['stats']) == 256
              and all(integer(v, 2**88-1) for v in data['stats']))
        self.serial, self.stats, self.frozen = data['serial'], data['stats'], data['frozen']
        for row in data['frames']:
            check(type(row) is dict and set(row) == set(Frame.__dataclass_fields__))
            f = Frame(**row)
            check(type(f.frame_id) is str and re.fullmatch('[1-9a-f][0-9a-f]{0,15}', f.frame_id)
                  and int(f.frame_id,16) <= self.serial and f.frame_id not in self._frames)
            check(type(f.pattern) is list and 2 <= len(f.pattern) <= 7 and f.punct in SIGNS)
            f.pattern = tuple(f.pattern)
            check(all(w == SLOT or type(w) is str and w.isalpha() and len(w) <= 6
                      and w == w.casefold() for w in f.pattern))
            n = f.pattern.count(SLOT)
            check(n < len(f.pattern) and n <= 2 and (n or len(f.pattern) == 2))
            check((f.pattern,f.punct) not in self._index)
            check(integer(f.corpus_freq) and f.corpus_freq and integer(f.uses)
                  and integer(f.tried,31) and number(f.heat,0,20))
            check(type(f.action_scores) is dict and set(f.action_scores) == set(ACTIONS)
                  and all(number(x,-4,4) for x in f.action_scores.values()))
            self._frames[f.frame_id] = f
            self._index[f.pattern,f.punct] = f.frame_id

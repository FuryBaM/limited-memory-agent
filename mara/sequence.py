"""V42. Transient distributed retrieval over bounded, speaker-local observations."""
from collections import defaultdict
from math import hypot
import re
from .emission import Competition
from .field import digest
from .semantic import Trace
from .synaptic import project

NEXT = "@next42"
WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def normalize(text):
    return " ".join(WORD.findall(text.casefold().replace("ё", "е")))


def unit(v):
    n = hypot(*v)
    return tuple(x / n for x in v) if n else ()


def cosine(a, b):
    return max(0., min(1., sum(x*y for x, y in zip(a, b))))


def difference(a, b):
    if len(a) != len(b):
        return None
    positions = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return positions[0] if len(positions) == 1 else None


class PredictiveCompetition(Competition):
    def opportunity_cost(self, cost, energy):
        # A prediction has to earn its emission even at full energy.
        return cost


class SequenceField:
    def competition(self):
        return PredictiveCompetition(self.cue)

    def __init__(self, core, sid, text):
        self.sid = sid
        self.layer = core.synaptic
        self.cue = normalize(text)
        self.rows = [r for r in core.associative.semantic.rows if r.speaker == sid and r.role == NEXT]
        # V41 stored only a digest of the cue. Keep exact recall until a
        # fresh observation supplies text for distributed retrieval.
        key = digest(" ".join(text.split()).casefold())
        self.legacy = [r for r in core.associative.semantic.rows
                       if (r.speaker, r.role, r.cue) == (sid, "@next41", key)]
        self.vectors = {}
        self.sources = {}
        self.surprise = None
        self.forecast = ""
        self.support = 0.

    def vector(self, word):
        layer = self.layer
        if word not in self.vectors:
            if word in layer.slots:
                v = tuple(layer.forward(word).data)
            else:
                # Reading an unseen token must not evict a learned one.
                v = unit(project(word, layer.d_core, layer.seed)) + (0.,)*layer.d_plast
            self.vectors[word] = v
        return self.vectors[word]

    def similarity(self, left, right):
        a = [self.vector(w) for w in left.split()]
        b = [self.vector(w) for w in right.split()]
        if not a or not b:
            return 0.
        aligned = sum(cosine(x,y) for x,y in zip(a,b)) / max(len(a),len(b))
        pooled = cosine(unit(tuple(map(sum, zip(*a)))), unit(tuple(map(sum, zip(*b)))))
        return .65 * aligned + .35 * pooled

    def compose(self):
        """Transfer one observed input/output contrast to a different context."""
        query = self.cue.split()
        # Index input contexts once. The three witnesses must independently
        # support the same change of one token, including its output position.
        pairs = defaultdict(list)
        for row in self.rows:
            words = tuple(row.cue.split())
            if len(words) == len(query):
                pairs[words].append((row.value.split(), row.strength))
        votes = defaultdict(float)
        lexical = defaultdict(float)
        for base, answers in pairs.items():
            pos = difference(base, query)
            if pos is None:
                continue
            for old, examples in pairs.items():
                if old == base or old[pos] != base[pos]:
                    continue
                new = old[:pos] + (query[pos],) + old[pos+1:]
                for left, w1 in examples:
                    for right, w2 in pairs.get(new, ()):
                        if left == right:
                            # The replacement preserved the observed continuation.
                            # Spread activation across this pair of words.
                            for answer, weight in answers:
                                value = " ".join(answer)
                                lexical[value] = max(lexical[value], weight*w1*w2)
                            continue
                        slot = difference(left, right)
                        if slot is None:
                            continue
                        for answer, weight in answers:
                            if len(answer) != len(left) or answer[slot] != left[slot]:
                                continue
                            result = answer.copy()
                            result[slot] = right[slot]
                            value = " ".join(result)
                            if len(value) <= 128:
                                votes[value] = max(votes[value], weight*w1*w2)
        for scores, source in ((votes, "composition"), (lexical, "lexical")):
            total = sum(scores.values()) or 1.
            for value, strength in scores.items():
                yield value, strength * strength / total, source

    def activate(self, contest):
        if not self.cue:
            return
        scores = {}

        def offer(text, value, source):
            if value > scores.get(text, 0.):
                scores[text] = value
                self.sources[text] = source

        # Alternative successors of a shared precursor can activate each other.
        contexts = defaultdict(dict)
        for row in self.rows:
            contexts[row.cue][normalize(row.value)] = row.strength
        spread = defaultdict(float)
        for neighbors in contexts.values():
            if self.cue in neighbors:
                for other, value in neighbors.items():
                    spread[other] = max(spread[other], neighbors[self.cue]*value)
        for row in self.rows:
            similarity = self.similarity(self.cue, row.cue)
            # Sharpen weak coincidences without a binary similarity cutoff.
            resonance = similarity**4
            offer(row.value, row.strength * resonance, "vector")
            offer(row.value, row.strength * spread[row.cue] * .65, "context")
        for value, strength, source in self.compose():
            offer(value, strength, source)
        if not any(row.cue == self.cue for row in self.rows):
            for row in self.legacy:
                offer(row.value, row.strength, "legacy")
        if scores:
            self.forecast = max(scores, key=scores.get)
            self.support = scores[self.forecast] / max(1., sum(scores.values()))
        for value, strength in scores.items():
            # A predictable continuation can convey little new information.
            # Habituation affects expression only. Repetitions still train prediction.
            overlap = self.similarity(self.cue, normalize(value))
            drive = strength * (1 - overlap**2 * strength)
            if drive <= contest.activations.get(value, 0.):
                self.sources.pop(value, None)
            else:
                contest.offer(value, drive)

    def observe(self, core, frame, text, trust):
        if not frame or not frame.previous.startswith("42:") or not self.cue:
            return
        previous = frame.previous[3:]
        self.surprise = 1 - frame.support * self.similarity(normalize(frame.forecast), self.cue)
        layer = core.associative
        if core.field.frozen or layer.frozen or len(text) > 128 or not previous:
            return
        rate = trust * (.12 + .55*self.surprise)
        known = False
        for row in self.rows:
            if row.cue != previous:
                continue
            if normalize(row.value) == self.cue:
                row.strength += rate*(1 - row.strength)
                row.salience = self.surprise
                known = True
            else:
                row.strength *= 1 - rate*.22
        if not known:
            layer.semantic.insert(Trace(self.sid, NEXT, previous, text, rate,
                                        self.surprise, pending=False), layer)

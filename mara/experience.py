"""V40: infer a missing association from overlapping, independently observed pairs."""
from .semantic import Recall

PREFIX = "exp:"


def predict(memory, sid, cue, role):
    direct = memory.recall(sid, cue, (role,))
    if direct.steps[0][2]:
        return direct  # never resolve an actual disagreement by analogy

    # Derive correspondences at read time. No extra persistent index, and no
    # inferred response ever becomes training evidence for another inference.
    pairs = {(r.cue, r.role) for r in memory.rows
             if r.speaker == sid and r.role.startswith(PREFIX)}
    cache = {}

    def read(c, r):
        if (c, r) not in cache:
            cache[c, r] = memory.recall(sid, c, (r,))
        return cache[c, r]

    candidates = {}
    for c, other in sorted(pairs):
        if c != cue or other == role:
            continue
        source = read(cue, other)
        if not source.answer:
            continue
        support = 0.
        for example, key in sorted(pairs):
            if key != role or (example, other) not in pairs:
                continue
            left, right = read(example, role), read(example, other)
            if not left.answer or not right.answer or left.answer != right.answer:
                support = 0.
                break
            support += min(left.confidence, right.confidence)
        if support:
            score = source.confidence * support / (support + .5)
            candidates[source.answer] = max(candidates.get(source.answer, 0.), score)
    ranking = tuple(sorted(candidates.items(), key=lambda pair: -pair[1]))
    if not ranking or ranking[0][1] < .45 or (len(ranking) > 1 and ranking[0][1]-ranking[1][1] < .15):
        return direct
    value, confidence = ranking[0]
    return Recall(value, confidence, ((role, cue, ranking),))

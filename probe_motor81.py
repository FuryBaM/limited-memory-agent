"""Standalone stress test of form recall with shared suffixes and novel stems."""
from collections import Counter
from random import Random

from mara.broca81 import Broca, pattern


def probe(start=9100, count=20):
    results = Counter()
    novel = Counter()
    for seed in range(start, start+count):
        rng = Random(seed)
        def words():
            return list(dict.fromkeys("".join(rng.choices("кмнпрстабуи", k=5))+"овать"
                                      for _ in range(50)))
        seen = words()
        decoder = Broca()
        samples = [(pattern(w),w) for w in seen for _ in range(rng.randint(1,3))]
        decoder.learn(samples, 1., .045)
        for word in seen:
            guess = decoder.render(pattern(word), 32)
            results["exact" if guess==word else ("wrong" if guess else "silent")] += 1
        for word in words():
            if word not in seen:
                guess = decoder.render(pattern(word), 32)
                novel["exact" if guess==word else ("wrong" if guess else "silent")] += 1
    return dict(seen=dict(results), unseen=dict(novel))


if __name__ == "__main__":
    print(probe())

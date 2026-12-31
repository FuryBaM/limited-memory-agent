"""Load test of a single crossing, independent of the speech and energy gates."""
import json
from pathlib import Path
from random import Random
from zlib import crc32

from mara.dialogue85 import CONTEXTS, ContextLanguage


def trial(seed,levels):
    rng = Random(seed)
    ids = iter(rng.sample(range(1,2**32),4*max(levels)))
    layer = ContextLanguage()
    pairs = []
    result = []
    for count in levels:
        while len(pairs)<count:
            left,right = next(ids),next(ids)
            neighbors = sorted((next(ids),next(ids)))
            for focus in (left,right):
                layer._observe(focus,neighbors)
            raw = b"".join(v.to_bytes(4,"little") for v in neighbors)
            pairs.append((left,right,crc32(raw)%CONTEXTS))
        layer.synapses.touched.clear()
        exact = matched = mixed = 0
        for left,right,_ in pairs:
            active = layer.synapses.contexts(left)
            destinations = {v for j in active for v in layer.synapses.decode(j)}-{left}
            matched += right in destinations
            mixed += bool(destinations-{right})
            exact += destinations=={right}
        result.append(dict(pairs=count,unique=len({j for _,_,j in pairs}),
                           matched=matched,mixed=mixed,exact=exact))
    return result


def evaluate(seeds=range(5),levels=(16,64,128,256,512)):
    runs = [trial(seed,levels) for seed in seeds]
    return [{key:sum(run[i][key] for run in runs) for key in runs[0][i]}
            for i in range(len(levels))]


if __name__=="__main__":
    report = evaluate()
    print(report)
    Path("capacity85.json").write_text(json.dumps(report),encoding="utf8")

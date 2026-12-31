"""Is the span address alone enough? Keep its grouping but remove overlap."""
from copy import deepcopy
import json
from pathlib import Path

from diagnose_v84 import (EXAMPLES, UNKNOWN, chain, fresh, intervene, phrase_id, read)


def isolated_mask(layer,focus):
    used = 0
    for mask,_ in layer.traces.values():
        used |= mask
    bits,heat = layer.traces[focus]
    free = ((1<<512)-1) ^ used
    new = 0
    for _ in range(bits.bit_count()):
        if not free:
            raise ValueError("no disjoint context available")
        bit = free & -free
        new |= bit
        free ^= bit
    layer.traces[focus] = (new,heat)


def evaluate(seeds=range(20)):
    rows = []
    for seed in seeds:
        c = fresh(seed)
        lines,questions = chain(seed)
        for line in lines:
            c.hear(line)
            c.advance(5)
        old = deepcopy(c.language)
        for n,v in zip(UNKNOWN,EXAMPLES):
            c.hear(f"{n} любит {v}.")
            c.advance(5)
        for q,answer in questions:
            focus = phrase_id(q)
            original = c.language
            try:
                c.language = deepcopy(original)
                intervene(c.language,old,focus,"neutral")
                intact = read(c,q)
                isolated_mask(c.language,focus)
                isolated = read(c,q)
            finally:
                c.language = original
            rows.append(dict(seed=seed,question=q,expected=answer,intact=intact,isolated=isolated))
    return dict(total=len(rows),same_groups=sum(r["intact"]["groups"]==r["isolated"]["groups"]
                                                 for r in rows),
                correct={k:sum(r[k]["prediction"]==r["expected"] for r in rows)
                         for k in ("intact","isolated")},rows=rows)


if __name__=="__main__":
    report = evaluate()
    print(report["correct"],report["same_groups"])
    Path("mask84.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")

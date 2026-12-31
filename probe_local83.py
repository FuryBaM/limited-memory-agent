"""Hold training fixed. Remove only lateral weights or fatigue at release."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnose_v78 import chain
from diagnose_v83 import fresh, Core83
from mara.dialogue83 import COUNT


def evaluate(seeds=range(20)):
    rows = []
    with TemporaryDirectory() as td:
        path = Path(td)/"state.json"
        for seed in seeds:
            lines,questions = chain(seed)
            c = fresh(seed)
            for line in lines:
                c.hear(line)
                c.advance(5)
            c.save(path)
            for q,answer in questions:
                row = dict(seed=seed,question=q,answer=answer)
                for arm in ("full","no_lateral","no_fatigue","neither"):
                    clone = Core83.load(path,backend="py")
                    a = clone.areas
                    if arm in ("no_lateral","neither"):
                        a.rows = bytearray(len(a.rows))
                    if arm in ("no_fatigue","neither"):
                        a.load = [0.]*COUNT
                    row[arm] = clone.hear(q).text
                rows.append(row)
    summary = {}
    for arm in ("full","no_lateral","no_fatigue","neither"):
        summary[arm] = dict(total=len(rows),correct=sum(r[arm]==r["answer"] for r in rows),
                            silent=sum(not r[arm] for r in rows),
                            changed=sum(r[arm]!=r["full"] for r in rows))
    return dict(summary=summary,rows=rows)


if __name__=="__main__":
    report = evaluate()
    print(report["summary"])
    Path("local83.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")

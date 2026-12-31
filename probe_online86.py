"""Independent online histories with one competing two-hop route."""
import json
from pathlib import Path
from random import Random

from diagnose_v86 import fresh


def scenario(seed):
    rng = Random(18600+seed)
    a,b,c,d = rng.sample("Юля Соня Варя Кира Лида Зоя Тамара Света Лара Катя".split(),4)
    x,y = rng.sample("лодку ручку сумочку вилку шапку ленту куртку свечу рубашку доску".split(),2)
    u = rng.choice(("берёт","любит","заказывает"))
    v = rng.choice(("продаёт","делает","забирает"))
    facts = [f"{a} {u} {x}.",f"{b} {v} {x}.",f"{c} {u} {y}.",f"{d} {v} {y}."]
    rng.shuffle(facts)
    return facts,f"Кто {v} то, что {u} {a}?",b,d


def evaluate(seeds=range(20)):
    rows = []
    for seed in seeds:
        facts,q,answer,other = scenario(seed)
        row = dict(seed=seed,facts=facts,question=q,answer=answer,distractor=other)
        for mode in ("off","word"):
            c = fresh(seed)
            c.feedback_path = mode
            for line in facts:
                c.hear(line)
                c.advance(5)
            row[mode] = c.hear(q).text
        rows.append(row)
    summary = {mode:dict(total=len(rows),correct=sum(r[mode]==r["answer"] for r in rows),
                         other=sum(r[mode]==r["distractor"] for r in rows),
                         silent=sum(not r[mode] for r in rows)) for mode in ("off","word")}
    return dict(summary=summary,rows=rows)


if __name__=="__main__":
    report = evaluate()
    print(report["summary"])
    Path("online86.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")

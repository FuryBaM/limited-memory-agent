"""One continuous conversation per branch. No evaluation or forced sleep."""
import json
from pathlib import Path

from diagnose_v89 import BRANCHES, fresh, scenes


def evaluate(seconds=120):
    lines,questions = next(scenes(0))
    rows = {}
    for mode in BRANCHES:
        c = fresh(0,mode)
        for text in lines:
            c.hear(text)
            c.advance(5)
        track = rows[mode] = []
        for t in range(seconds):
            turn = c.hear(questions[t%2][1])
            event = c.last_modulation or {}
            track.append(dict(t=t,answer=turn.text,energy=c.energy,
                              reserve=c.reserve.level,dopamine=c.chemistry.dopamine,
                              sleep=c.chemistry.sleep_depth,dw=event.get("dw",0.),
                              rounds=(c.loop_event or {}).get("rounds",0)))
            c.advance(1)
    return rows


if __name__=="__main__":
    data = evaluate()
    for mode,rows in data.items():
        print(mode,"answers",sum(bool(r["answer"]) for r in rows),
              "min reserve",min(r["reserve"] for r in rows),
              "peak sleep",max(r["sleep"] for r in rows),
              "total |dw|",sum(r["dw"] for r in rows))
    Path("continuous89.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),
                                         encoding="utf8")

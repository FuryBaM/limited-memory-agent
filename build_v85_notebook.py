"""Kaggle diagnostics for the V85 context projection."""
import json
from build_v84_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V85 · Контекст в весах ансамблей
CPU · Internet · GITHUB_TOKEN · Run All. Скачай mara_v85.json.
20 сидов, 40 вопросов в каждом условии. Проверяем перенос после шести новых описаний и ответы при разрыве связи.
""")
    for i in (1,5,6):
        src = "".join(cells[i]["source"]).replace("84","85").replace("Core83","Core85")
        cells[i] = cell(cells[i]["cell_type"],src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v85.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
summary = report["summary"]
labels = dict(before="Сразу",late="После нагрузки",no_fast="Без быстрых следов",no_weights="Без новых весов")
for name,v in summary.items():
    print(name,"· вопросов",v["total"],"· пик",v["peak"])
    for arm,r in v["arms"].items():
        if name.startswith("broken"):
            print(labels[arm],"· прогноз без основания",r["predictions"],"· ответ без основания",r["responses"])
        else:
            print(labels[arm],"· верный прогноз",r["predicted"],"· верная речь",r["spoken"],
                  "· ошибки речи",r["responses"]-r["spoken"],"· расход",round(r["cost"],4))
''')
    cells[3] = cell("markdown", """
## Перенос после новых описаний
Сверху число верных прогнозов после 0–6 описаний. Снизу сравнение прогноза и речи V85.
На двух последних строках после нагрузки по отдельности очищены быстрые следы и контекстные веса. Каждый вопрос задаётся независимой копии.
""")
    graph = "".join(cells[4]["source"]).split("    p = [",1)[1]
    cells[4] = cell("code",'''
s = summary["v85"]
for rows,legend in [([(str(i),a["correct"],b["correct"]) for i,(a,b) in enumerate(zip(summary["v83"]["curve"],s["curve"]))],("V83","V85")),
                    ([(labels[k],v["predicted"],v["spoken"]) for k,v in s["arms"].items()],("Прогноз","Речь"))]:
    p = ['''+graph)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v85.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

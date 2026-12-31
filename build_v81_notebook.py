"""Small Kaggle notebook. Build the native motor kernels from source."""
import json
from build_v80_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V81 · Пластичная речь
CPU · Internet · секрет GITHUB_TOKEN · Run All. Скачай mara_v81.json.
Каждый вопрос получает отдельное ядро после десяти описаний. Между вопросом и повтором проходит пять секунд без подсказок.
""")
    src = "".join(cells[1]["source"]).replace("mara80-", "mara81-").replace("diagnose_v80","diagnose_v81")
    cells[1] = cell("code", src.replace("Core80","Core81"))
    cells[2] = cell("code", '''
report = evaluate()
out = work / "mara_v81.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
for name,row in report["summary"].items():
    print(name, "· пик",row["peak"])
    for k in ("first","repeat"):
        v = row[k]
        print(k, "· верно",v["correct"],"· тишина",v["silent"],"· ошибки",v["wrong"],
              "· верный прогноз",v["predicted"],"· расход речи на вопрос",round(v["cost"],4))
''')
    cells[3] = cell("markdown", """
## Произнесено верно · доля всех вопросов
Сначала V80. Затем два контроля. В первом меняется только цена, во втором работает Брока со старой ценой. Четвёртая строка показывает V81.
В последних двух меняется опыт V81. При разрыве связи прежний ответ больше не подтверждён.
""")
    src = "".join(cells[4]["source"])
    cells[4] = cell("code", src.replace('"V79","V80","Без модуляции","Без распространения"', '"V80","Только цена","Брока · старая цена","V81"'))
    cells[5] = cell("markdown", """
## Свободное общение
ask подаёт внешнюю реплику. В строке Мара показан только озвученный текст. Прогноз и predict читают внутреннюю память. rest(5) даёт времени пройти.
save() сохраняет снимок. start("state81.json") восстанавливает. Для старых снимков речевые веса начинают с нуля.
""")
    src = "".join(cells[6]["source"]).replace("Core80","Core81").replace("state80","state81")
    cells[6] = cell("code", src.replace("def predict(prefix):",'''    if agent.motor_event:
        print("Брока · символов",agent.motor_event["symbols"],"· расход",round(r.action_cost,4))
def predict(prefix):'''))
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v81.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n", encoding="utf8")

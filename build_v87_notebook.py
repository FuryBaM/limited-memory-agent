"""Interactive delayed feedback and held-out evaluation."""
import json
from build_v86_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V87 · Учиться завершать размышление
CPU · Internet · GITHUB_TOKEN · Run All. Скачай mara_v87.json.
Восемь тренировочных сидов, затем двадцать новых. Обучаются веса выбора действия. Слова ответа приходят только оценщику.
""")
    src = "".join(cells[1]["source"]).replace("mara86-","mara87-")
    src = src.replace('"diagnose_v86.py"','"diagnose_v86.py","diagnose_v87.py"')
    src = src.replace('"diagnose_v86",','"diagnose_v86","diagnose_v87",')
    src = src.replace("from diagnose_v86 import evaluate, fresh, Core86","from diagnose_v87 import evaluate, fresh, Core87, Policy")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v87.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
s = report["summary"]
labels = dict(direct="Прямой вопрос",long_direct="Длинный прямой",chain="Две связи",swap="Смена имени",
              missing="Нет второй связи",late="После нагрузки",broken="Разрыв после нагрузки")
modes = dict(v86="V86",cold="До обучения",trained="После обучения")
print("Внешних исходов",sum(r["feedback"] for r in report["training"]))
for name,row in s.items():
    print(labels[name],"· вопросов",row["total"])
    for m,title in modes.items():
        v = row[m]
        print(title, "· верно" if row["grounded"] else "· без основания",
              v["correct"] if row["grounded"] else v["answers"],
              "· оборотов",round(v["rounds"],2),"· расход эха",round(v["echo"],4),
              "· всего",round(v["total"],4),"· пик",v["peak"])
''')
    cells[4] = cell("code","".join(cells[4]["source"]).replace("answered","answers"))
    cells[5] = cell("markdown", """
## Свободный опыт
После Run All Мара получает обученные веса выбора, язык пустой. start(trained=False) начинает без них.
Задай вопрос через ask, затем до следующей реплики вызови outcome(1,0) для полезного ответа или outcome(0,1) при вреде.
При тишине внешнего токена нет. save() и start("state87.json") сохраняют и восстанавливают опыт. Незакрытый исход после загрузки аннулируется.
""")
    src = "".join(cells[6]["source"]).replace("Core86","Core87").replace("state86","state87")
    src = src.replace("def start(path=None):","def start(path=None,trained=True):")
    src = src.replace("def ask(text):",'''    if not path and trained:
        agent.echo_policy = Policy.restore(report["policy"])
def ask(text):''')
    src = src.replace('print("Оборотов",v["rounds"],"· выбран оборот",v["selected"]','print("Оборотов",v["rounds"],"· выбор",v["choice"]')
    cells[6] = cell("code",src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v87.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

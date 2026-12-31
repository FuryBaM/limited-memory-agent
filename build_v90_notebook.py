"""Kaggle audience experiment without external messaging."""
import json
from build_v89_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V90 · Кому адресовать реплику
CPU · Internet для исходников · секрет GITHUB_TOKEN · Run All.
Скачай mara_v90.json. Здесь только симуляция. Ни одно сообщение не отправляется людям.
Моторные планы приходят из V89. Стенд задаёт моменты выбора. Мара выбирает адресата или тишину.
После 400 возможностей реакции переходят к другим участникам.
""")
    src = "".join(cells[1]["source"]).replace("mara89-","mara90-")
    src = src.replace('"diagnose_v89.py"','"diagnose_v89.py","diagnose_v90.py"')
    src = src.replace('"diagnose_v89",','"diagnose_v89","diagnose_v90",')
    src = src.replace("from diagnose_v89 import evaluate, fresh, Core89, DopaminePolicy",
                      "from diagnose_v90 import evaluate, ROLES, Initiative")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v90.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent==Path.cwd() else str(out)))
s = report["summary"]
print("Серий",len(report["runs"]),"· планов",len(report["pool"]),"· разных слов",len(set(x["word"] for x in report["pool"])))
labels = ["Любая реакция","Только верно","По теме","Случайно","Тишина"]
for title,mode in zip(["Отклик","Без обучения","Перемешано","Польза"],s):
    print(title,"· доли всех возможностей в процентах")
    for k,row in s[mode].items():
        print(k,*(round(100*v,1) for v in [row[r]["share"] for r in ROLES]+[row["silent"]]))
print("Полезность и повторный выбор на следующем шаге")
for r in ROLES:
    data = s["social"]["after"][r]
    print(r,"· верно",round(100*(data["useful"] or 0),1),"%")
    for k in ("ignored","answered"):
        item = data[k]
        print(k,item["hits"],"/",item["total"])
''')
    cells[3] = cell("markdown","""
## Доля всех возможностей, %
Синий — последние 200 шагов до смены, оранжевый — первые 40 после, зелёный — последние 200 после.
Собеседники сгруппированы по текущему поведению. В режиме «Польза» подкрепляется точность ответа.
""")
    cells[4] = cell("code",'''
for title,mode in zip(["Отклик","Без обучения","Перемешано","Польза"],s):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 340" width="100%">',
         f'<text x="4" y="16">{title}</text>']
    for i,(label,r) in enumerate(zip(labels,(*ROLES,None))):
        y = 28+i*62
        p.append(f'<text x="4" y="{y+28}">{label}</text>')
        for j,(k,color) in enumerate(zip(("before","switch","after"),("#255388","#ab5613","#127460"))):
            row = s[mode][k]
            v = row[r]["share"] if r else row["silent"]
            p.append(f'<rect x="155" y="{y+j*18}" width="{300*v}" height="14" fill="{color}"/><text x="{160+300*v}" y="{y+j*18+13}">{100*v:.1f}</text>')
    display(SVG("".join(p)+"</svg>"))
''')
    cells[5] = cell("markdown","""
## Ручная симуляция
Выполни offer() для очередного моторного плана. Если выбран адресат, вызови react(1) для отклика или react(0) по истечении ожидания.
Веса по адресатам видны через agent.weights. Для сброса повтори ячейку ниже.
""")
    cells[6] = cell("code",'''
from itertools import cycle
agent = Initiative("ABCD",42)
plans = cycle(report["pool"])
def offer():
    if agent.pending:
        print("Сначала react(1) или react(0)")
        return
    agent.advance()
    plan = next(plans)
    sid,_ = agent.choose(plan["support"],len(plan["word"]))
    print((sid,plan["word"]) if sid else "Тишина")
    print("Энергия",round(agent.energy,3),"· запас",round(agent.reserve.level,3))
def react(value):
    if agent.pending:
        print("Импульс",agent.settle(*agent.pending[:2],value))
    else:
        print("Нет открытого действия")
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v90.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

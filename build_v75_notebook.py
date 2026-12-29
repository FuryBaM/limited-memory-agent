"""CPU notebook for the V75 closed-loop trial."""
import json
from build_v74_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V75 · Как выбор меняет будущий опыт
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачать mara_v75.json можно после расчёта.
5 миров × 20 исходных состояний × 3 ветки. Только при подготовке исходных состояний используется живой шум.
Затем active выбирает один из трёх источников. Yoked получает маршрут другой копии, common получает один общий маршрут на мир.
""")
    src = "".join(cells[1]["source"]).replace("mara74-","mara75-")
    src = src.replace('folder / "diagnose_v74.py"', 'folder / "diagnose_v75.py"')
    src = src.replace('"diagnose_v74.py",','"diagnose_v75.py","diagnose_v74.py",')
    src = src.replace('"diagnose_v74",','"diagnose_v75","diagnose_v74",')
    cells[1] = cell("code",src.replace("from diagnose_v74","from diagnose_v75"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v75.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("RDSEED",sum(r["hardware"] for r in report["worlds"]),"ОС",sum(r["fallback"] for r in report["worlds"]))
for name,r in report["groups"].items():
    print(name,"· пик",r["peak"],"· полезность",round(r["value"],3))
    print("Расхождение выбора на старте, в конце и после общего опыта",*(f"{r['preference'][i]:.2%}" for i in (0,-2,-1)))
    print("Совпадение с собой и с другими",f'{r["own"]:.2%}',f'{r["other"]:.2%}')
for k in ("yoked","common"):
    for stage in ("end","followup"):
        e = report["effects"][k+"_preference_"+stage]
        print("Active минус",k,stage,"· разница ± стандартная ошибка, п.п.",round(100*e["mean"],2),"±",round(100*e["se"],2))
''')
    cells[3] = cell("markdown","""
## Проверка на одних и тех же 48 предложениях
Графики показывают расхождение выбора между копиями, расхождение группировок и разделение классов.
Последняя точка — после 60 секунд покоя и 96 одинаковых наблюдений. Здесь оценки источников сохраняются.
""")
    chart = "".join(cells[4]["source"]).split("for k,t in")[0]
    chart = chart.replace('("Старт","A","B","A2","Покой","+192")','("Старт","24","48","72","96","+96")')
    cells[4] = cell("code",chart+'''
chart("preference","Доля несовпадающих выборов")
chart("grouping","Расхождение группировок")
chart("separation","Разделение классов")
''')
    cells[5:5] = [cell("markdown","## Собственный опыт\nПервая ячейка создаёт среду, последняя делает один шаг. Повторяй шаг, чтобы увидеть, что выбирает Мара и какие исходы получает."),
                  cell("code",'''
from diagnose_v75 import world
agent = fresh(rank_mode="live",mode="off",initiation=0.)
agent.hear("старт")
warm,_,_,frames = world(42)
for x in warm:
    agent.bank("A").respond(x,True)
agent.set_rank("off")
agent.bank("A").stochastic = agent.stochastic = False
steps = iter(frames)
'''),cell("code",'''
menu,results = next(steps)
picked = agent.prefer(menu)
x,good,bad = results[picked]
agent.experience_source(picked,x,good,bad)
print("Доступны",list(menu),"выбор",picked,"польза",good,"вред",bad)
print("Прогноз после опыта",agent.sources[picked])
''')]
    cells[9] = cell("code","".join(cells[9]["source"]).replace("74","75"))
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v75.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

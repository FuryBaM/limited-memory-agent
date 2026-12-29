"""Kaggle CPU diagnostics for the marginal value of search."""
import json
from build_v67_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V68 · Стоил ли следующий шаг своей цены?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v68.json.
Три сценария по 40 парных сидов. Сборка и расчёт займут несколько минут.
""")
    src = "".join(cells[1]["source"]).replace("mara67-","mara68-")
    src = src.replace('folder / "diagnose_v67.py"', 'folder / "diagnose_v68.py"')
    src = src.replace('"diagnose_v67.py",','"diagnose_v68.py","diagnose_v67.py",')
    src = src.replace('"diagnose_v67",','"diagnose_v68","diagnose_v67",')
    cells[1] = cell("code",src.replace("from diagnose_v67","from diagnose_v68"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from diagnose_v68 import Routes, INPUTS
report = evaluate()
out = work / "mara_v68.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
for name,rows in report["scenarios"].items():
    print(name,"· итог · после смены · ошибка · цена · глубина · пик")
    for policy,row in rows.items():
        a = row["avg"]
        print(f'{policy:10} {a["net"]:6.3f} {row["early"]["net"]:6.3f} {a["loss"]:7.4f} {a["cost"]:7.4f} {a["depth"]:4.2f} {row["peak"]:3}')
    p = rows["plastic"]["avg_paired"]["fixed"]
    print("Вклад обучения",round(p["delta"],4),"побед",p["wins"],"поражений",p["losses"])
    print("Проход · число · сдвиг · спад энтропии · выигрыш после цены")
    for r in rows["plastic"]["levels"]:
        print(f'{r["level"]:4.0f} {r["count"]:6} {r["change"]:8.4f} {r["entropy_drop"]:+8.4f} {r["reward"]:+8.4f}')
''')
    cells[3] = cell("markdown","""
## Как читать графики
Plan — поиск V65. Context — V67. Fixed — V68 с постоянной вероятностью 0.5.
Plastic учится по уменьшению ошибки прогноза за вычетом цены прохода.
Итог отражает пользу и вред маршрута с учётом затрат. Пунктир отмечает смены.
Точки усредняют полные маршруты за десять эпизодов. Окно после смены — 15 эпизодов.
Quiet — без помех, both — внутренний шум и сбои, expensive — те же помехи при цене
0.02 вместо 0.0006. Каждый следующий проход оценивается только там, где выполнен.
""")
    chart = "".join(cells[4]["source"])
    cells[4] = cell("code",chart+'''
    chart(scenario,rows,"loss","ошибка прогноза",130,145,(0,.5,1))
''')
    for i in (5,6):
        cells[i] = cell(cells[i]["cell_type"],"".join(cells[i]["source"]).replace("67","68"))
    cells[10] = cell("markdown","""
## Отдельный агент · один шаг
Повторяй step() в новой ячейке. На развилке видны условные вероятности
продолжения. После полного маршрута показана оценка каждого завершённого прохода.
Диалог выше работает в другом экземпляре ядра.
""")
    src = "".join(cells[11]["source"]).replace("FEATURES","INPUTS").replace('"Вероятности"','"Вероятности продолжить"')
    src = src.replace("    agent.advance",'''    if nxt is None and world.route is not None:
        print("Оценка проходов", agent.feedback if full_route else [])
    agent.advance''').replace('    obs = world.reset() if world.stage==3 else world.observe()', '''    global full_route
    if world.stage==3:
        obs = world.reset()
        full_route = world.stage==0
    else:
        obs = world.observe()''').replace(' and world.route is not None','')
    cells[11] = cell("code",src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v68.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

"""Kaggle CPU diagnostics for contextual planning."""
import json
from build_v66_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V67 · Помогает ли контекст выбрать глубину?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v67.json.
Три сценария, каждый на 40 парных сидах. Сборка и расчёт займут несколько минут.
""")
    src = "".join(cells[1]["source"]).replace("mara66-","mara67-")
    src = src.replace('folder / "diagnose_v66.py"', 'folder / "diagnose_v67.py"')
    src = src.replace('"diagnose_v66.py",','"diagnose_v67.py","diagnose_v66.py",')
    src = src.replace('"diagnose_v66",','"diagnose_v67","diagnose_v66",')
    cells[1] = cell("code",src.replace("from diagnose_v66","from diagnose_v67"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from diagnose_v67 import Routes, FEATURES
report = evaluate()
out = work / "mara_v67.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
for name,rows in report["scenarios"].items():
    print(name,"· итог · после смены · вред % · глубина · работа · пик")
    for policy,row in rows.items():
        a = row["avg"]
        print(f'{policy:10} {a["net"]:6.3f} {row["early"]["net"]:6.3f} {100*a["harm"]:5.1f} {a["depth"]:4.2f} {a["work"]:5.2f} {row["peak"]:3}')
    for key in ("avg_paired","early_paired"):
        p = rows["context"][key]["constant"]
        print(key,"вклад контекста",round(p["delta"],4),"побед",p["wins"],"поражений",p["losses"])
''')
    cells[3] = cell("markdown","""
## Как читать графики
Plan — планирование V65. Learned — V66. Constant — V67 с постоянным вектором
оценки глубины. Context — V67 с сигналами внутреннего состояния.
Quiet — без помех, both — внутренний шум и сбои, expensive — те же помехи при цене
0.02 вместо 0.0006. Итог учитывает пользу, вред и затраты расчёта.
Пунктир отмечает смены среды. Точки усредняют полные маршруты за десять эпизодов.
После смены учитываются первые 15 эпизодов каждого из двух переходов.
""")
    for i in (5,6):
        cells[i] = cell(cells[i]["cell_type"],"".join(cells[i]["source"]).replace("66","67"))
    src = "".join(cells[11]["source"]).replace('        print("Вероятности"', '''        print("Контекст",dict(zip(FEATURES,map(lambda v:round(v,3),agent.context))))
        print("Вероятности"''')
    cells[11] = cell("code",src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v67.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

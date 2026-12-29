"""Kaggle CPU notebook for online computation budgeting."""
import json
from build_v65_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V66 · Когда стоит думать дольше?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v66.json.
Три сценария, каждый на 40 сидах. Сборка и расчёт займут несколько минут.
""")
    src = "".join(cells[1]["source"]).replace("mara65-","mara66-")
    src = src.replace('folder / "diagnose_v65.py"', 'folder / "diagnose_v66.py"')
    src = src.replace('"diagnose_v65.py",','"diagnose_v66.py","diagnose_v65.py",')
    src = src.replace('"diagnose_v65",','"diagnose_v66","diagnose_v65",')
    cells[1] = cell("code",src.replace("from diagnose_v65","from diagnose_v66"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from diagnose_v66 import Routes
report = evaluate()
out = work / "mara_v66.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
for name,rows in report["scenarios"].items():
    print(name,"· итог · вред % · цена · глубина · без расчёта % · пик")
    for policy,row in rows.items():
        a = row["avg"]
        print(f'{policy:10} {a["net"]:6.3f} {100*a["harm"]:5.1f} {a["cost"]:6.4f} {a["depth"]:4.2f} {100*a["skip"]:5.1f} {row["peak"]:3}')
    p = rows["learned"]["paired"]["untrained"]
    print("Вклад обучения",round(p["delta"],4),"побед",p["wins"],"поражений",p["losses"])
''')
    cells[3] = cell("markdown","""
## Как читать графики
Plan и adaptive воспроизводят V65. Untrained оставляет регуляцию V66 без обучения
ценности глубины. Learned обновляет её после реального опыта.
Quiet — без помех, both — внутренний шум и сбои, expensive — те же помехи при цене
0.02 вместо 0.0006. Итог учитывает пользу, вред и затраты расчёта.
Пунктир отмечает смены среды. Точки усредняют полные маршруты за десять эпизодов.
""")
    src = "".join(cells[4]["source"])
    src = src.replace("chart(name,rows)","chart(name,rows,key,label,scale,base,ticks)")
    src = src.replace('"· итог с учётом цены"', 'label').replace("in (-1,0,1)", "in ticks")
    src = src.replace("80-65*v","base-scale*v").replace('80-65*p["net"]','base-scale*p[key]')
    src = src.replace("chart(scenario,rows)",'''chart(scenario,rows,"net","итог",65,80,(-1,0,1))
    chart(scenario,rows,"depth","глубина",26,145,(0,1,2,3,4,5))''')
    cells[4] = cell("code",src)
    for i in (5,6):
        src = "".join(cells[i]["source"]).replace("65","66")
        cells[i] = cell(cells[i]["cell_type"],src)
    cells[10] = cell("markdown","""
## Отдельная среда · один шаг
Речевой контур выше остался прежним. Здесь запускается отдельное ядро.
Повторяй step() в новой ячейке. На развилке выводятся вероятности глубин от 0 до 5.
После исхода можно посмотреть agent.estimates или изменить agent.price в диапазоне от 0 до 1.
""")
    src = "".join(cells[11]["source"]).replace('fresh(policy="adaptive")','fresh()')
    src = src.replace("    nxt,good",'''    if len(obs[1])>1:
        print("Вероятности", [round(p,3) for p in agent.regulation["probabilities"]])
    nxt,good''')
    cells[11] = cell("code",src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v66.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

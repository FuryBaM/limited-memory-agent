"""Kaggle CPU diagnostics for spontaneous attention."""
import json
from build_v70_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V71 · Что происходит в тишине?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v71.json.
После пяти вымышленных слов следуют 80 секунд модельного времени.
В первых шести опытах нет внешних заданий. Последние два проверяют конкуренцию.
""")
    src = "".join(cells[1]["source"]).replace("mara70-","mara71-")
    src = src.replace('folder / "diagnose_v70.py"', 'folder / "diagnose_v71.py"')
    src = src.replace('"diagnose_v70.py",','"diagnose_v71.py","diagnose_v70.py",')
    src = src.replace('"diagnose_v70",','"diagnose_v71","diagnose_v70",')
    cells[1] = cell("code",src.replace("from diagnose_v70","from diagnose_v71"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v71.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
runs = report["scenarios"]
print("Опыт · старт · готово · затухло · многошаговые · цена · пик")
for name,row in runs.items():
    a = row["avg"]
    print(f'{name:12} {a["started"]:5.2f} {a["completed"]:5.2f} {a["faded"]:5.2f} {a["multi"]:5.2f} {a["cost"]:6.3f} {row["peak"]:3}')
    if "external" in a:
        print("Внешние",a["external_done"],"/",a["external"],"ожидание",round(a["wait"],3),"длительность",round(a["latency"],3),"тактов")
''')
    cells[3] = cell("markdown","""
## Проверка источника активности
Empty — без опыта. Off — очередь не принимает внутренние сигналы.
No replay — отключён вклад покоя в возбуждение V49.
Open loop — внутренние задачи читают память, обратное воздействие на активации выключено.
Closed — полный контур. Reverse — слова поданы в обратном порядке.
Mixed off и mixed — 20 внешних запросов без внутренних задач и вместе с ними.
Цветные линии показывают среднее по 40 сидам. Примеры ниже взяты с первого сида.
""")
    cells[4] = cell("code",'''
def chart(key,title):
    print(title)
    modes = ("no_replay","open_loop","closed","mixed")
    top = max(.01,max(r[key] for mode in modes for r in runs[mode]["curve"]))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 430 196">']
    for y in (0,.5,1):
        p.append(f'<path d="M43 {144-130*y}H412" stroke="#999" opacity=".4"/><text x="0" y="{148-130*y}" font-size="11">{top*y:.2f}</text>')
    for t in (0,20,40,60,80):
        p.append(f'<text x="{39+4.6*t}" y="161" font-size="10">{t} с</text>')
    for i,mode in enumerate(modes):
        color=("#b24c28","#7541a6","#17659b","#008565")[i]
        pts=" ".join(f'{43+4.6*(j+1)},{144-130*r[key]/top}' for j,r in enumerate(runs[mode]["curve"]))
        p.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"/>')
        p.append(f'<text x="{20+i*105}" y="186" fill="{color}" font-size="12">{mode}</text>')
    display(SVG("".join(p)+"</svg>"))
chart("active","Сумма активаций")
chart("started","Запущено внутренних задач с начала опыта")
chart("energy","Оставшаяся энергия")
for mode in ("closed","reverse"):
    print(mode,"· секунда · задача · шаг · переход")
    for e in runs[mode]["example"][:14]:
        print(e["tick"]/10,e["number"],e["step"],e["cue"],"→",e["value"])
''')
    for i in (5,6):
        cells[i] = cell(cells[i]["cell_type"],"".join(cells[i]["source"]).replace("70","71"))
    cells[10] = cell("markdown","""
## Свой опыт без команд планировщику
Это отдельное ядро с ручными часами. Измени слова, выполни ячейку и проверь
порядок переходов. Для продолжения вызови silence(20). События показывают
внутреннюю обработку выученных переходов. Это не реплики Мары.
""")
    cells[11] = cell("code",'''
agent = fresh(mode="off")
for word in ("дом","сад","дерево","лист","ветер"):
    agent.hear(word)
def silence(seconds):
    for _ in range(round(10*seconds)):
        agent.advance(.1)
        e = agent.event
        if e and e["tick"]==agent.ticks:
            print(e["tick"]/10,e["number"],e["cue"],"→",e["value"],"вклад",round(e["injected"],3))
    print("Начато",agent.started,"завершено",agent.completed,"затухло",agent.faded)
silence(80)
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v71.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

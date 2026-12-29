"""Small CPU notebook for online control experiments."""
import json
from build_v72_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V73 · Учится ли ядро распределять внимание?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v73.json.
20 сидов × 3 режима. На каждом сиде 48 пакетов по четыре задачи.
В начале важен быстрый старт, затем непрерывность, затем снова быстрый старт.
Ядро получает только отложенную пользу и вред по завершённым задачам.
""")
    src = "".join(cells[1]["source"]).replace("mara71-","mara73-").replace("mara72-","mara73-")
    src = src.replace('folder / "diagnose_v72.py"', 'folder / "diagnose_v73.py"')
    src = src.replace('"diagnose_v72.py",','"diagnose_v73.py","diagnose_v72.py",')
    src = src.replace('"diagnose_v72",','"diagnose_v73","diagnose_v72",')
    cells[1] = cell("code",src.replace("from diagnose_v72","from diagnose_v73"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from statistics import mean
report = evaluate()
out = work / "mara_v73.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Режим · оценка · ожидание · энергия · память · разделение · пик")
for mode,r in report["groups"].items():
    print(mode,*(round(mean(r["series"][k]),4) for k in ("score","wait","energy")),
          round(r["retention"],4),round(r["after"],4),r["peak"])
for control,rows in report["comparisons"].items():
    print("Adaptive минус",control,"· среднее ± стандартная ошибка · победы")
    for phase,r in rows.items():
        print(phase,round(r["mean"],4),"±",round(r["se"],4),r["wins"],"/",len(report["seeds"]))
''')
    cells[3] = cell("markdown","""
## Динамика по парам пакетов
Fixed держит четыре параметра в середине диапазона. Explore пробует противоположные отклонения без обучения. Adaptive использует те же пробы и меняет веса по результатам.
Каждая точка усредняет две пробы. Вертикальные линии разделяют три условия. Оценка учитывает пользу, вред, ошибку прогноза и расход энергии.
""")
    cells[4] = cell("code",'''
def chart(key,title):
    lines = {}
    for mode,r in report["groups"].items():
        v = r["series"][key]
        lines[mode] = [mean(v[i:i+2]) for i in range(0,len(v),2)]
    lo = min(map(min,lines.values()))
    hi = max(map(max,lines.values()))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="550" height="230" viewBox="0 0 550 230"><rect width="550" height="230" fill="white"/>',
         f'<text x="10" y="19">{title}</text><text x="2" y="43">{hi:.3f}</text><text x="2" y="185">{lo:.3f}</text>',
         '<path d="M220 30V185 M380 30V185 M60 185H540" stroke="#ccc"/>']
    for i,((mode,values),color) in enumerate(zip(lines.items(),("#566780","#b45923","#007562"))):
        points = " ".join(f"{70+20*j},{185-145*(x-lo)/max(1e-10,hi-lo)}" for j,x in enumerate(values))
        p.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2"/><text x="{70+i*160}" y="212" fill="{color}">{mode}</text>')
    display(SVG("".join(p)+"</svg>"))
for key,title in zip(("score","wait","energy","accuracy","error","hold","age","noise","inhibition"),
                     ("Оценка пакета","Тактов до старта","Модельная энергия","Совпадение с исходным кодом","Ошибка прогноза","Удержание","Приоритет ожидания","Шум","Торможение")):
    chart(key,title)
''')
    cells[6] = cell("code","".join(cells[6]["source"]).replace("72","73"))
    cells[8:] = [cell("markdown","## Свой опыт с очередью\nМеняй пользу и вред в resolve и повторяй последнюю ячейку. Обычный outcome в чате обучает диалоговый контур. Для регулятора нужен исход задачи."),
                 cell("code","agent = fresh(mode='off')"),
                 cell("code",'''
for _ in range(2):
    jobs = [agent.signal(i,0,6,.6) for i in range(4)]
    agent.advance(2.4)
    for key in jobs:
        j = agent.jobs[key]
        agent.resolve(key,1/(1+(j.first-j.born-1)/4),0.)
print("Медленные веса",agent.regulator.weights)
print("Следующая проба",agent.controls())
''')]
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v73.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

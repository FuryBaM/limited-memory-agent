"""CPU-only symbolic curiosity experiment."""
import json
from build_v90_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V91 · Новизна, шум и цена обучения
CPU · Internet для получения исходников · секрет GITHUB_TOKEN · Run All.
Скачай mara_v91.json. В этом опыте четыре источника сообщают пары чисел.
Память общая. Награды за сам контакт нет. Показаны 20 серий по 600 возможностей выбора.
""")
    src = "".join(cells[1]["source"]).replace("mara90-","mara91-")
    src = src.replace('"diagnose_v90.py"','"diagnose_v90.py","diagnose_v91.py"')
    src = src.replace('"diagnose_v90",','"diagnose_v90","diagnose_v91",')
    src = src[:src.index("# Input datasets")] + '''
sys.path.insert(0,str(REPO))
from diagnose_v91 import evaluate, start, stats, SOURCES
from IPython.display import FileLink, display, SVG
'''
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v91.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent==Path.cwd() else str(out)))
labels = dict(repeat="Повтор",stable="Связи",noise="Шум",gradual="Усложнение")
for mode,title in zip(("progress","frozen","free","matched"),("Прогресс","Выбор заморожен","Обновления бесплатны","Равная экспозиция шуму")):
    data = report["summary"][mode]["sources"]
    n = sum(v["n"] for v in data.values())
    print(title,"· контактов",n)
    for k,row in data.items():
        print(labels[k],f'{100*row["n"]/n:.1f}% · |ΔW| {row["dw"]:.3f} · прогресс {row["progress"]:+.3f}')
s = report["summary"]["progress"]
kinds = dict(stable="Стабильно",noise="Шум",unpriced="Шум без затрат")
for k,title in kinds.items():
    a = s[k]
    b = a["end"]
    print(title,f'· расход {b["burn"]:.3f} · согласованность {b["coherence"]:.3f}')
    for period,point in (("immediate","end"),("recovered","rest")):
        counts = a[period]
        n = sum(counts.values())-counts["wait"]
        print(point,f'· знакомые связи {100*a[point]["known"]:.2f}% · повтор {counts["repeat"]}/{n} контактов')
''')
    cells[3] = cell("markdown","""
## Нагрузка на копиях одной памяти
По горизонтали 40 наблюдений за 20 модельных секунд, по вертикали от 0 до 1.
У третьей копии отключена стоимость обновления весов только на время шумовой нагрузки.
""")
    cells[4] = cell("code",'''
for key,title in (("energy","Энергия"),("known","Точность на знакомых связях"),("known_error","Ошибка на знакомых связях"),("dw","Длина шага весов"),("sleep","Глубина покоя")):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 490 220" width="100%">',
         f'<text x="5" y="18">{title}</text>']
    for y in (0,.5,1):
        p.append(f'<path d="M35 {175-140*y}h440" stroke="#ccc"/><text x="3" y="{179-140*y}">{y}</text>')
    for i,(k,col) in enumerate(zip(kinds,("#187252","#b54519","#3a50a1"))):
        pts = " ".join(f"{35+j*440/39},{175-140*r[key]}" for j,r in enumerate(s[k]["curve"]))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        p.append(f'<text x="{30+135*i}" y="204" fill="{col}">{kinds[k]}</text>')
    display(SVG("".join(p)+"</svg>"))
''')
    cells[5] = cell("markdown","""
## Свободный опыт
step() даёт один выбор с наблюдением. repeat_steps(30) выполняет 30 подряд.
rest(60) продвигает время. show() показывает состояние. Повторный запуск ячейки сбрасывает опыт.
""")
    cells[6] = cell("code",'''
agent,world = start(42)
def show():
    a = stats(agent,world)
    print("Энергия",round(a["energy"],3),"· точность",a["known"],"· покой",round(a["sleep"],3))
def step():
    agent.advance(10)
    sid,token = agent.initiate()
    if sid is None:
        print("Пауза")
        return
    x,y = world.next(sid)
    event = agent.receive(sid,token,x,y)
    print(sid,labels[world.roles[sid]],x,"→",y,{k:round(v,4) for k,v in event.items()})
def repeat_steps(n=30):
    for _ in range(n):
        step()
    show()
def rest(seconds=60):
    agent.advance(round(10*seconds))
    show()
show()
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v91.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

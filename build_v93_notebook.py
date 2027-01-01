"""Compact CPU notebook with isolated libmara build and interactive memory."""
import json
from build_v92_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V93 · Когда воспоминание устарело
CPU · Internet для исходников · секрет GITHUB_TOKEN · Run All.
Скачай mara_v93.json. Сравнение V92, торможения старой связи, переноса влияния на подтверждённую альтернативу и медленного переноса.
Цифры показывают долю правильных прогнозов на 16 затронутых строках.
""")
    src = "".join(cells[1]["source"]).replace("mara92-","mara93-")
    src = src.replace('"diagnose_v92.py"','"diagnose_v92.py","diagnose_v93.py"')
    src = src.replace('"diagnose_v92",','"diagnose_v92","diagnose_v93",')
    src = src.replace("from diagnose_v92 import evaluate, start, stats, POINTS",
                      "from diagnose_v93 import evaluate, AdaptiveReplay, MODES, POINTS")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v93.json"
out.write_text(json.dumps(report,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent==Path.cwd() else str(out)))
s = report["summary"]
labels = dict(stable="Стабильная среда",noise="Шум",unpriced="Шум без цены записи",
              change="Новые правила",return_label="Возврат старых правил")
labels["return"] = labels.pop("return_label")
names = ["V92","Торможение","Перенос","Медленный"]
for case,title in labels.items():
    print(title,"· секунды",POINTS)
    for mode,name in zip(MODES,names):
        print(name,*(f'{100*p["affected"]:.1f}%' for p in s[case][mode]))
''')
    cells[3] = cell("markdown","""
## Точность по ходу опыта
В парных опытах время отсчитывается с начала покоя. Затем отдельная непрерывная серия A → B → A.
В каждой её фазе 8 предъявлений на строку. Девятая точка показывает результат после минуты отдыха.
""")
    cells[4] = cell("code",'''
def plot(case,title,axis,offset=0):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 510 238" width="100%">',
         f'<text x="5" y="18">{title}</text>']
    for y in (0,.5,1):
        p.append(f'<path d="M36 {175-140*y}h448" stroke="#ccc"/><text x="4" y="{179-140*y}">{y}</text>')
    for t in axis:
        p.append(f'<text x="{29+448*(t-axis[0])/(axis[-1]-axis[0])}" y="195">{t}</text>')
    for i,(m,color) in enumerate(zip(MODES,("#245696","#bd5b19","#157955","#8242ae"))):
        vals = s[case][m][offset:offset+len(axis)]
        pts = " ".join(f'{36+448*(t-axis[0])/(axis[-1]-axis[0])},{175-140*v["affected"]}' for t,v in zip(axis,vals))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{("5 3","3 2","none","8 3")[i]}"/>')
        p.append(f'<text x="{22+i*118}" y="222" fill="{color}">{names[i]}</text>')
    display(SVG("".join(p)+"</svg>"))
for case,title in labels.items():
    plot(case,title+" · секунды",POINTS)
for i,title in enumerate(("A1","B","A2")):
    plot("continuous",title+" · предъявления и отдых",list(range(1,10)),9*i)
''')
    cells[5] = cell("markdown","""
## Ручной опыт
learn(0, 3, 8) предъявляет связь 8 раз. Попробуй learn(0, 5, 3), затем rest(60) и read(0).
reset("slow") начинает заново с медленным переносом. Остальные режимы — v92, inhibit, redirect.
""")
    cells[6] = cell("code",'''
def reset(mode="redirect"):
    global agent
    agent = AdaptiveReplay("ABCD",42,mode=mode)
def learn(x,y,n=1):
    for _ in range(n):
        agent.advance(10)
        agent.observe(x,y)
    read(x)
def read(x):
    for name,row in (("Рабочие веса",agent.memory[x]),("Архив",agent.archive(x)),
                     ("Подтверждения",agent.confirmed[x]),("Влияние",agent.read(x))):
        print(name,[round(v,3) for v in row])
def rest(seconds=60):
    agent.advance(round(seconds*10))
    print("Энергия",round(agent.energy,3))
reset()
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v93.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

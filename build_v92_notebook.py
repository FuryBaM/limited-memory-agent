"""Build an isolated Kaggle replay experiment with native V63 consolidation."""
import json
from build_v90_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V92 · Возврат памяти во время сна
CPU · Internet для исходников · секрет GITHUB_TOKEN · Run All.
Скачай mara_v92.json. Во время отдыха доступны только внутренние состояния и часы.
Точность на четырёх знакомых связях и по всем 28 строкам считается снаружи.
""")
    src = "".join(cells[1]["source"]).replace("mara90-","mara92-")
    src = src.replace('"diagnose_v90.py"','"diagnose_v90.py","diagnose_v91.py","diagnose_v92.py"')
    src = src.replace('"diagnose_v90",','"diagnose_v90","diagnose_v91","diagnose_v92",')
    src = src.replace("from diagnose_v90 import evaluate, ROLES, Initiative",
                      "from diagnose_v92 import evaluate, start, stats, POINTS")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v92.json"
out.write_text(json.dumps(report,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent==Path.cwd() else str(out)))
s = report["summary"]
labels = dict(stable="Стабильный поток",noise="Шум",unpriced="Шум без цены записи",
              change="Смена правил",continuous="Реактивация с начала",no_transfer="Без переноса V63")
arms = dict(off="Покой",replay="Возврат",shift="Сдвиг")
for k,title in labels.items():
    print(title,"· 60 секунд")
    for mode,rows in s[k].items():
        a,b = rows[0],rows[POINTS.index(60)]
        print(arms[mode],f'· знакомые {100*a["known"]:.2f} → {100*b["known"]:.2f}% · все {100*a["all"]:.2f} → {100*b["all"]:.2f}% · расход {b["burn"]:.3f}')
''')
    cells[3] = cell("markdown","""
## Восстановление, доля правильных ответов
Слева направо 0, 10, 30, 60 и 120 секунд покоя. Сдвиг подменяет выходы архива циклической перестановкой.
В двух нижних опытах сравниваются только покой и возврат.
""")
    cells[4] = cell("code",'''
def plot(kind,key):
    title = labels[kind] + (" · знакомые" if key=="known" else " · все")
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 228" width="100%">',
         f'<text x="6" y="17">{title}</text>']
    for y in (0,.5,1):
        p.append(f'<path d="M38 {168-135*y}h432" stroke="#ccc"/><text x="4" y="{172-135*y}">{y}</text>')
    for t in POINTS:
        p.append(f'<text x="{32+t*3.6}" y="190">{t}</text>')
    for i,(a,color) in enumerate(zip(s[kind],("#28578c","#147750","#ac4822"))):
        pts = " ".join(f'{38+r["t"]*3.6},{168-135*r[key]}' for r in s[kind][a])
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{("6 3","none","2 3")[i]}"/>')
        p.append(f'<text x="{32+i*148}" y="216" fill="{color}">{arms[a]}</text>')
    display(SVG("".join(p)+"</svg>"))
for k in labels:
    plot(k,"known")
    plot(k,"all")
''')
    cells[5] = cell("markdown","""
## Ручной опыт
В этой ячейке реактивация включена постоянно. learn(0, 3) предъявляет связь, read(0) показывает оценки.
rest(60) продвигает часы на минуту. Для чистого старта повтори ячейку.
""")
    cells[6] = cell("code",'''
from mara.replay92 import Replay
agent = Replay("ABCD",42)
def learn(x,y):
    agent.advance(10)
    print(agent.observe(x,y))
def read(x):
    print("Рабочие веса", [round(p,4) for p in agent.memory[x]])
    print("Поддержка V63", [round(p,4) for p in agent.read(x)])
def rest(seconds=60):
    agent.advance(round(seconds*10))
    print("Энергия",round(agent.energy,4),"· суммарный расход реактивации",round(agent.replay_cost,4))
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v92.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

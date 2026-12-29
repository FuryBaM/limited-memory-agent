"""Kaggle CPU notebook for action-conditioned prediction."""
import json
from build_v64_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V65 · Окупается ли планирование?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v65.json.
Три пути, отложенный исход, две скрытые смены правил. Четыре способа выбора
действия на 40 одинаковых сидах. Запуск на CPU может занять несколько минут.
""")
    src = "".join(cells[1]["source"]).replace("mara64-","mara65-")
    src = src.replace('folder / "diagnose_v64.py"', 'folder / "diagnose_v65.py"')
    src = src.replace('"diagnose_v64.py",','"diagnose_v65.py","diagnose_v64.py",')
    src = src.replace('"diagnose_v64",','"diagnose_v65","diagnose_v64",')
    cells[1] = cell("code",src.replace("from diagnose_v64","from diagnose_v65"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from diagnose_v65 import Routes
report = evaluate()
out = work / "mara_v65.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
for scenario,rows in [*report["scenarios"].items(),("Без коротких стартов",report["control"])]:
    print(scenario,"· итог · вред % · цена · глубина · после смены · пик")
    for policy,row in rows.items():
        a = row["avg"]
        print(f'{policy:9} {a["net"]:6.3f} {100*a["harm"]:5.1f} {a["cost"]:6.4f} {a["depth"]:4.2f} {row["early"]["net"]:6.3f} {row["peak"]:3}')
''')
    cells[3] = cell("markdown","""
## Что сравниваем
Reactive опирается на выученную суммарную оценку. One прогнозирует один переход
и далее использует выученную оценку. Plan просматривает до трёх переходов.
Adaptive выбирает глубину по уверенности, разнице вариантов, запасу энергии и цене.
Итог равен пользе минус 1,25 вреда и расходы на просмотр модели.
Quiet — без помех, internal — шум V64, slip — случайное отклонение от маршрута,
both — обе помехи. Пунктир отмечает смену среды. Графики показывают среднее
за каждые десять эпизодов, включая только старты с выбором.
""")
    cells[4] = cell("code",'''
def chart(name,rows):
    print(name,"· итог с учётом цены")
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 205">']
    for v in (-1,0,1):
        y = 80-65*v
        parts.append(f'<path d="M30 {y}H410" stroke="#999" opacity=".6"/><text x="3" y="{y+4}" font-size="11">{v}</text>')
    for i in range(4):
        x=30+i*125
        parts.append(f'<path d="M{x} 12v148" stroke="#888" stroke-dasharray="3 4"/><text x="{x-5}" y="178" font-size="11">{i*60}</text>')
    for i,(policy,row) in enumerate(rows.items()):
        color=("#a54e28","#7254b0","#17659b","#008565")[i]
        pts=" ".join(f'{30+375*(j+.5)/18},{80-65*p["net"]}' for j,p in enumerate(row["curve"]))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        parts.append(f'<text x="{25+i*98}" y="200" fill="{color}" font-size="12">{policy}</text>')
    display(SVG("".join(parts)+"</svg>"))
for scenario,rows in report["scenarios"].items():
    chart(scenario,rows)
''')
    for i in range(5,10):
        src = "".join(cells[i]["source"]).replace("Core64","Core65").replace("state64","state65")
        if i==6:
            src = src.replace("from mara.dialogue64 import Core65","from mara.dialogue65 import Core65")
        cells[i] = cell(cells[i]["cell_type"],src)
    cells.extend([cell("markdown","""
## Один реальный шаг
Это отдельное ядро. Запусти ячейку, затем повторяй step() в новой ячейке.
В values каждая альтернатива содержит раздельные прогнозы пользы и вреда.
Итог приходит только после выбора. None обозначает конец пути.
"""),cell("code",'''
agent = fresh(policy="adaptive")
world = Routes(42,slip=.18)
def step():
    obs = world.reset() if world.stage==3 else world.observe()
    decision = agent.choose(*obs)
    print("Наблюдение",obs,"Решение",decision)
    nxt,good,bad = world.step(decision.action)
    error = agent.settle(nxt[0] if nxt else None,good,bad)
    agent.advance(.1)
    print("Исход",nxt,good,bad,"Ошибка",round(error,3),"Энергия",round(agent.energy,3))
step()
''')])
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v65.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

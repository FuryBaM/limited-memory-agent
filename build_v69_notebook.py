"""Small Kaggle CPU notebook for the V69 transfer test."""
import json
from build_v68_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V69 · Помогает ли отложенное подкрепление?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v69.json.
Сначала ядро сравнит 16 вариантов на шести сидах. Затем оно проверит выбранные
параметры на трёх новых мирах и 40 других сидах. Потребуется несколько минут.
""")
    src = "".join(cells[1]["source"]).replace("mara68-","mara69-")
    src = src.replace('folder / "diagnose_v68.py"', 'folder / "diagnose_v69.py"')
    src = src.replace('"diagnose_v68.py",','"diagnose_v69.py","diagnose_v68.py",')
    src = src.replace('"diagnose_v68",','"diagnose_v69","diagnose_v68",')
    cells[1] = cell("code",src.replace("from diagnose_v68","from diagnose_v69"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from diagnose_v69 import Paths, TEST, Laws
report = evaluate()
out = work / "mara_v69.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
chosen = Laws(**report["ranking"][0]["laws"])
print("Подбор · балл · след · шаг · метапластичность · температура")
for r in report["ranking"]:
    print(round(r["score"],5),*r["laws"].values())
for name,rows in report["scenarios"].items():
    print(name,"· итог · после смены · A2 · цена · энергия · память A1 % · пик")
    for policy,row in rows.items():
        a = row["avg"]
        print(f'{policy:6} {a["net"]:6.3f} {row["early"]["net"]:6.3f} {row["phases"][2]["net"]:6.3f} {a["cost"]:7.4f} {a["energy"]:5.2f} {100*row["retention"]:5.1f} {row["peak"]:3}')
    print("Записи A1 % · ошибка при возврате, через 10 эпизодов и к концу A2")
    for policy,row in rows.items():
        print(f'{policy:6} {100*row["survival"]:5.1f}',*[round(v,4) for v in row["recall_mse"]])
    for k,p in rows["full"]["paired"].items():
        print("full против",k,"разница",round(p["delta"],4),"побед",p["wins"],"поражений",p["losses"])
''')
    cells[3] = cell("markdown","""
## Перенос на новые маршруты
V68 — предыдущая версия. Base — выбранные начальный шаг и температура.
Trace добавляет перенос подкрепления на ранние проходы, meta меняет скорость
обучения по динамике ошибки. Full включает оба механизма.
Long — два длинных пути, unequal — разная длина, costly — дорогой поиск и помехи.
После смены учитываются первые 10 эпизодов обеих смен. Память A1 — доля
изученных меняющихся исходов, чьи оценки точно сохранились к концу B.
Записи A1 — доля сохранившихся ячеек. Ошибка при возврате измеряет расхождение
оценок с концом A1 на двух изменяемых путях. Эти проверки не меняют память.
""")
    cells[4] = cell("code",'''
def chart(name, rows, key, label, lo, hi):
    print(name, label)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 210">']
    for i in range(5):
        y=15+34*i
        parts.append(f'<path d="M50 {y}H425" stroke="#999" opacity=".5"/><text x="2" y="{y+4}" font-size="11">{hi-(hi-lo)*i/4:.2f}</text>')
    for j,phase in enumerate(("A1","B","A2")):
        parts.append(f'<text x="{70+162*j}" y="171" font-size="12">{phase}</text>')
    for i,(policy,row) in enumerate(rows.items()):
        color=("#666","#a54e28","#7254b0","#17659b","#008565")[i]
        pts=" ".join(f'{78+162*j},{151-136*(p[key]-lo)/(hi-lo)}' for j,p in enumerate(row["phases"]))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        parts.append(f'<text x="{28+i*83}" y="197" fill="{color}" font-size="12">{policy}</text>')
    display(SVG("".join(parts)+"</svg>"))
for name,rows in report["scenarios"].items():
    chart(name,rows,"net","балл по фазам",-.75,1.)
    chart(name,rows,"second","доля решений с двумя и более проходами",0,1)
    chart(name,rows,"eta","средний шаг обучения",0,.6)
''')
    for i in (5,6):
        cells[i] = cell(cells[i]["cell_type"],"".join(cells[i]["source"]).replace("68","69"))
    cells[10] = cell("markdown","""
## Ручной опыт
Здесь отдельное ядро с выбранными параметрами. Повторяй step() в новой ячейке.
Reward — собственный выигрыш прохода, credit включает последующие проходы.
Ввод текста выше работает в отдельном экземпляре.
""")
    cells[11] = cell("code",'''
agent = fresh(laws=chosen)
world = Paths(42,TEST["unequal"])
def step():
    global full_route
    if world.stage is None:
        obs = world.reset()
        full_route = world.stage==0
    else:
        obs = world.observe()
    decision = agent.choose(*obs)
    nxt,good,bad = world.step(decision.action)
    error = agent.settle(nxt[0] if nxt else None,good,bad)
    print("Действие",decision.action,"Глубина",decision.depth,"Польза",good,"Вред",bad)
    if nxt is None and full_route:
        print("Проходы",agent.feedback)
    agent.advance(.1)
    print("Ошибка",round(error,3),"Энергия",round(agent.energy,3),"Шаг",round(agent.eta,4))
step()
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v69.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

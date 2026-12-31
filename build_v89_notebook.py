"""Four policy controls and an interactive dopamine reserve."""
import json
from build_v88_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V89 · Запас дофамина и самоподкрепление
CPU · Internet · GITHUB_TOKEN · Run All. Скачай mara_v89.json.
Три варианта V89 и контроль V88. Между учебными вопросами переносим веса выбора и запас с секундой восстановления.
Каждый из 180 проверочных вопросов получает отдельную копию весов.
""")
    src = "".join(cells[1]["source"]).replace("mara88-","mara89-")
    src = src.replace('"diagnose_v88.py"','"diagnose_v88.py","diagnose_v89.py"')
    src = src.replace('"diagnose_v88",','"diagnose_v88","diagnose_v89",')
    src = src.replace("from diagnose_v88 import evaluate, fresh, Core88, DopaminePolicy",
                      "from diagnose_v89 import evaluate, fresh, Core89, DopaminePolicy")
    cells[1] = cell("code",src)
    src = "".join(cells[2]["source"]).replace("mara_v88","mara_v89")
    cells[2] = cell("code",src[:src.index("modes =")] + '''
modes = dict(v88="V88",reserve="Запас",self="Самооценка",verified="С проверкой")
for m,title in modes.items():
    print(title,"· исходов",sum(r[m]["feedback"] for r in report["training"]))
    if m in report["no_feedback"]:
        events = report["no_feedback"][m]
        print("12 повторов без отзыва · сумма |ΔW|",round(sum(e["dw"] for e in events),5),
              "· запас",round(events[-1]["reserve"],4))
''' + src[src.index("for name,row"):])
    cells[4] = cell("code","".join(cells[4]["source"]) + '''
def plot(title,data,lines):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 202" width="100%">',
         f'<text x="4" y="18">{title}</text>']
    for y in (0,.5,1):
        p.append(f'<path d="M36 {160-y*125}h468" stroke="#ccc"/><text x="3" y="{164-y*125}">{y}</text>')
    for i,(k,label,col) in enumerate(lines):
        points = " ".join(f"{36+j*468/(len(data)-1)},{160-125*v[k]}" for j,v in enumerate(data))
        p.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="2"/>')
        p.append(f'<text x="{36+150*i}" y="190" fill="{col}">{label}</text>')
    display(SVG("".join(p)+"</svg>"))
plot("Стимуляция 30 с · отдых 60 с · повтор",report["stress"],
     [("reserve","Запас","#174b82"),("pulse","Импульс","#af420d")])
plot("Запас за 72 учебных вопроса",
     [{m:r[m]["reserve"] for m in modes if m!="v88"} for r in report["training"]],
     [(m,modes[m],col) for m,col in zip(list(modes)[1:],("#174b82","#af420d","#147557"))])
''')
    cells[5] = cell("markdown", """
## Свободный опыт
По умолчанию загружены веса выбора verified и пустой язык. Другие варианты запускаются через
start(mode="self") или start(mode="reserve"). Для нулевых поправок добавь trained=False.
После ask("фраза") можно дать outcome(1,0) или outcome(0,1). rest(30) продвигает время на 30 секунд.
save() и start("state89.json") сохраняют и возвращают состояние. Открытый токен при загрузке аннулируется.
""")
    src = "".join(cells[6]["source"]).replace("Core88","Core89").replace("state88","state89")
    src = src.replace('trained=True):','trained=True,mode="verified"):').replace("else fresh()","else fresh(mode=mode)")
    src = src.replace('report["policy"]','report["weights"][mode]')
    src = src.replace('    activity()','    activity()\n    levels()').replace('    agent.advance(seconds)','    agent.advance(seconds)\n    levels()')
    src = src.replace("def ask(text):",'''def levels():
    print(agent.mode89,"· запас",round(agent.reserve.level,4),"· дофамин",round(agent.chemistry.dopamine,4))
def ask(text):''')
    cells[6] = cell("code",src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v89.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

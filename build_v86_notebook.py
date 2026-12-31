"""Compact paired experiment for motor feedback before speech."""
import json
from build_v85_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V86 · Речевое эхо перед ответом
CPU · Internet · GITHUB_TOKEN · Run All. Скачай mara_v86.json.
20 сидов. Четыре копии одной памяти V85 получают один вопрос. Проверяем вклад эха при ответе, без повторного обучения между копиями.
""")
    for i in (1,5,6):
        src = "".join(cells[i]["source"]).replace("85","86")
        src = src.replace("def activity():",'''    if agent.loop_event:
        v = agent.loop_event
        print("Оборотов",v["rounds"],"· выбран оборот",v["selected"],"· расход",round(v["cost"],5))
def activity():''')
        cells[i] = cell(cells[i]["cell_type"],src)
    cells[5] = cell("markdown", """
## Свободный опыт
После Run All ядро V86 учится с первой реплики. Попробуй по очереди в новой ячейке

```python
start()
ask("Лена выбирает скрипку.")
rest(5)
ask("Рита хранит скрипку.")
rest(5)
ask("Кто хранит то, что выбирает Лена?")
```

«Прогноз» показывает отдельное чтение памяти до эха. Нулевой выбранный оборот означает исходный сигнал. Обороты расходуют энергию, итоговая речь может быть пустой. save() сохраняет состояние, start("state86.json") восстанавливает. Снимки V85 также читаются.
""")
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v86.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
s = report["summary"]
labels = dict(direct="Прямой вопрос",chain="Две связи",swap="Смена имени",missing="Нет второй связи",
              late="После нагрузки",broken="Разрыв после нагрузки")
modes = dict(off="Без оборота",pulse="Импульс",scrambled="Слово задом наперёд",word="Слово")
for name,row in s.items():
    print(labels[name],"· вопросов",row["total"])
    for m,title in modes.items():
        v = row[m]
        print(title, "· верно" if row["grounded"] else "· без основания",
              v["correct"] if row["grounded"] else v["answered"],
              "· оборотов",round(v["rounds"],2),"· расход эха",round(v["cost"],4),"· пик",v["peak"])
''')
    cells[3] = cell("markdown", """
## Ответы на одинаковых снимках
На зелёных графиках показана доля правильных ответов. На оранжевых показана доля ответов без достаточного основания, там ниже лучше.
""")
    cells[4] = cell("code",'''
for name,row in s.items():
    color,key = ("#117763","correct") if row["grounded"] else ("#ad5017","answered")
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 160" width="100%">',
         f'<text x="3" y="20" font-weight="bold">{labels[name]}</text>']
    for i,(mode,label) in enumerate(modes.items()):
        y = 34+i*30
        pct = 100*row[mode][key]/row["total"]
        p.append(f'<text x="3" y="{y+14}">{label}</text><rect x="190" y="{y}" width="{pct*2.5}" height="17" fill="{color}"/><text x="{196+pct*2.5}" y="{y+14}">{pct:.1f}%</text>')
    display(SVG("".join(p)+"</svg>"))
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v86.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

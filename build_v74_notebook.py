"""CPU notebook for divergence under unrecorded rank noise."""
import json
from build_v73_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V74 · Что остаётся после отключения шума?
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v74.json.
Три группы по 100 экземпляров из одного снимка. Shared — один поток на всех.
Independent — разные воспроизводимые потоки. Live — новые слова RDSEED с резервом ОС.
Сырые случайные слова не записываются. Повторный запуск live даст новую выборку.
""")
    src = "".join(cells[1]["source"]).replace("mara73-","mara74-")
    src = src.replace('folder / "diagnose_v73.py"', 'folder / "diagnose_v74.py"')
    src = src.replace('"diagnose_v73.py",','"diagnose_v74.py","diagnose_v73.py",')
    src = src.replace('"diagnose_v73",','"diagnose_v74","diagnose_v73",')
    cells[1] = cell("code",src.replace("from diagnose_v73","from diagnose_v74"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v74.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
for name,r in report["groups"].items():
    print(name,"· пик",r["peak"],"· RDSEED",r["hardware"],"· ОС",r["fallback"])
    print("Совпадение с собой и другим после 192 наблюдений",*(f"{v:.2%}" for v in r["persistence"].values()))
    print("Сходство группировок с собой и другим",*(f"{v:.2%}" for v in r["structural_persistence"].values()))
    print("Вариантов расписания",r["unique_schedules"],"· расхождение",f'{r["schedule_disagreement"]:.2%}')
    print("Разброс весов регулятора",*[round(v,3) for v in r["weight_sd"]])
''')
    cells[3] = cell("markdown","""
## Память и внимание
Линии показывают средние по группе. A, B, A2 — три фазы по 8 пакетов.
Затем идут 60 секунд покоя и 192 общих наблюдения без шума конкуренции.
Первая метрика сравнивает номера победителей. Вторая сравнивает, какие пары примеров попали в один чанк, независимо от его номера.
Третья показывает, насколько лучше совпадают примеры одного класса по сравнению с разными классами.
В последнем графике точки показывают среднее ожидание задач при переносе только четырёх весов в чистую очередь.
""")
    cells[4] = cell("code",'''
def chart(key,title):
    series = [v[key] for v in report["groups"].values()]
    lo = min(0,min(map(min,series)))
    hi = max(.01,max(map(max,series)))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="550" height="260" viewBox="0 0 550 260"><rect width="550" height="260" fill="white"/>',
         f'<text x="8" y="20">{title}</text>']
    for i in range(5):
        y = 36+i*38
        p.append(f'<path d="M58 {y}H523" stroke="#ddd"/><text x="3" y="{y+4}" font-size="12">{hi-(hi-lo)*i/4:.3f}</text>')
    for i,(name,v) in enumerate(report["groups"].items()):
        color = ("#345484","#af510e","#00806a")[i]
        points = [(65+450*j/(len(v[key])-1),188-152*(x-lo)/(hi-lo)) for j,x in enumerate(v[key])]
        if key=="wait":
            for x,y in points:
                p.append(f'<circle cx="{x}" cy="{y}" r="2" fill="{color}"/>')
        else:
            coords = " ".join(f"{x},{y}" for x,y in points)
            p.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        p.append(f'<text x="{65+i*150}" y="244" fill="{color}">{name}</text>')
    labels = ("1","20","40","60","80","100") if key=="wait" else ("Старт","A","B","A2","Покой","+192")
    for i,s in enumerate(labels):
        p.append(f'<text x="{65+i*90}" y="211" text-anchor="middle">{s}</text>')
    display(SVG("".join(p)+"</svg>"))
for k,t in (("disagreement","Расхождение победителей"),("grouping","Расхождение группировок"),("separation","Разделение классов"),("wait","Ожидание в тактах · номер экземпляра")):
    chart(k,t)
''')
    cells[5] = cell("markdown","## Живое ядро\nПо умолчанию включён live. Вызови ask('Привет') или start(rank_mode='seeded') для лабораторного режима. Команда save() сохраняет состояние без последовательности шума.")
    src = "".join(cells[6]["source"]).replace("73","74").replace("amplitude=.03):",'amplitude=.03, rank_mode="live"):')
    cells[6] = cell("code",src.replace("fresh(precision=", "fresh(rank_mode=rank_mode, precision="))
    cells[8:] = [cell("code","print(clock49.call(lambda c: vars(c.rank).copy()))")]
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v74.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

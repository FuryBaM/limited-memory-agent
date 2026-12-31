"""Small paired diagnostic with a separate interactive session."""
import json
from build_v82_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V83 · Локальная конкуренция
CPU · Internet · секрет GITHUB_TOKEN · Run All. Скачай mara_v83.json.
20 сидов, два вопроса. Для отложенного вопроса отдельное ядро получает ещё шесть описаний без предварительной проверки.
""")
    src = "".join(cells[1]["source"]).replace("82","83")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v83.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
for name,row in report["summary"].items():
    print(name, "· пик",row["peak"],"· сохранилось",row["retained"],"из",row["first"]["correct"])
    for k in ("first","repeat","late"):
        v = row[k]
        print(k,"· верно",v["correct"],"· тишина",v["silent"],"· ошибки",v["wrong"],"· верный прогноз",v["predicted"])
        if k!="repeat":
            print("Расход на вопрос",round(v["total_cost"],4),"· изменилось ячеек при отключении локальных весов и адаптации",round(v["change"],1))
''')
    cells[3] = cell("markdown", """
## Доля ответов и активность
Синим показана V82, зелёным V83. Пересечение измеряется индексом Жаккара.
Сравниваем вопрос с расширенной формулировкой того же вопроса и с расширенной формулировкой другого вопроса о том же герое.
""")
    cells[4] = cell("code",'''
p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 490" width="100%">']
for j,(name,color) in enumerate((("v82","#2169a1"),("v83","#117763"))):
    row = report["summary"][name]
    p.append(f'<text x="{240+j*100}" y="20" fill="{color}">{name}</text>')
    metrics = [(row[k]["correct"]/row[k]["total"],label) for k,label in
               zip(("first","repeat","late"),("Сразу","Повтор","После новых фактов"))]
    for stage,title in (("first","До"),("late","После")):
        metrics.extend((row[stage][k],title+" · "+label) for k,label in
                       zip(("active","same","different"),("активность","тот же вопрос","другой вопрос")))
    for i,(value,label) in enumerate(metrics):
        y = 30+50*i+19*j
        if not j:
            p.append(f'<text x="3" y="{y+21}">{label}</text>')
        p.append(f'<rect x="225" y="{y}" width="{250*value}" height="15" fill="{color}"/><text x="{230+250*value}" y="{y+13}">{100*value:.1f}%</text>')
display(SVG("".join(p)+"</svg>"))
''')
    for i in (5,6):
        src = "".join(cells[i]["source"]).replace("82","83")
        cells[i] = cell(cells[i]["cell_type"],src.replace("def activity():",'''def activity():
    print("Активные чанки",{k:len(v) for k,v in agent.areas.state.items()},"из 1024 в каждой области")'''))
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v83.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

"""Lightweight Kaggle notebook for the V83 memory lesion experiment."""
import json
from build_v83_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V84 · Что именно забывается
CPU · Internet · GITHUB_TOKEN · Run All. Скачай mara_v84.json.
Ядро V83 без изменения правил. После десяти описаний добавляем шесть новых и проверяем две формулировки на отдельных копиях.
""")
    src = "".join(cells[1]["source"]).replace("mara83-","mara84-").replace("diagnose_v83","diagnose_v84")
    cells[1] = cell("code",src.replace('"diagnose_v81.py",','').replace('("diagnose_v84.py"))','("diagnose_v84.py",))').replace('"diagnose_v81",',''))
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v84.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
s = report["summary"]
print("Вопросов",s["total"],"· пик записей",s["peak"])
print("Веса контекста · уменьшились",s["decreased"],"· выросли",s["increased"])
labels = dict(before="До нагрузки",knockout="Удалили след",idle="Только пауза",late="После нагрузки",
              weights="Старые веса",traces="Старые следы",remove="Только освободили слот",
              one="Вернули один след",neutral="След без старого усиления",literal="Исходная формулировка")
for name,r in s["arms"].items():
    print(labels[name],"· прогноз",r["predicted"],"· речь",r["spoken"],"· тишина",r["silent"])
''')
    cells[3] = cell("markdown", """
## Наличие следа и правильный прогноз
Верхний график показывает число вопросов после каждого нового описания.
Нижний сравнивает прогноз и речь. Все вмешательства выполнены на копиях. Свободный диалог ниже их не использует.
""")
    cells[4] = cell("code",'''
for rows,legend in [([(str(v["step"]),v["present"],v["predicted"]) for v in s["curve"]],("След на месте","Прогноз")),
                    ([(labels[k],v["predicted"],v["spoken"]) for k,v in s["arms"].items()],("Прогноз","Речь"))]:
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 555 {48*len(rows)+35}" width="100%">']
    for j,color in enumerate(("#236192","#117763")):
        p.append(f'<text x="{240+152*j}" y="18" fill="{color}">{legend[j]}</text>')
        for i,row in enumerate(rows):
            y = 30+i*48+j*18
            width = 265*row[1+j]/s["total"]
            if not j:
                p.append(f'<text x="3" y="{y+21}">{row[0]}</text>')
            p.append(f'<rect x="240" y="{y}" width="{width}" height="14" fill="{color}"/><text x="{245+width}" y="{y+12}">{row[1+j]}</text>')
    display(SVG("".join(p)+"</svg>"))
''')
    for i in (5,6):
        cells[i] = cell(cells[i]["cell_type"],"".join(cells[i]["source"]).replace("state83","state84"))
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v84.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

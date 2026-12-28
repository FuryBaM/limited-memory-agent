"""Kaggle CPU ablation of V61 block excitability."""
import json
from build_v60_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V61 · Возбудимость блоков
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All.
Во всех режимах работает след победителей V60-B. Сравниваем запрет на два шага
(fixed), свободный выбор (off), усталость (fatigue) и усталость с облегчением (both).
Скачай mara_v61.json после прогона.
""")
    src = "".join(cells[1]["source"]).replace("mara60-","mara61-")
    src = src.replace('folder / "diagnose_v60.py"', 'folder / "diagnose_v61.py"')
    src = src.replace('"diagnose_v60.py",','"diagnose_v61.py","diagnose_v60.py",')
    src = src.replace('"diagnose_v60",','"diagnose_v61","diagnose_v60",')
    cells[1] = cell("code",src.replace("from diagnose_v60","from diagnose_v61"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v61.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Тактов/с", report["timing"]["ticks_s"])
print("Затухание одного банка за 10 тактов, мкс",report["timing"]["decay_10_ticks_us"])
print(report["costs"])
def table(title, rows):
    print(title, "· %")
    print("        знаком. слева чужой справа чужой синт.чужие")
    for name,r in rows.items():
        a=r["avg"]
        values=[a["cold"]["known"]]+[a[k]["novel"] for k in
                ("left","shuffled_left","right","shuffled_right")]+[a["synthetic"]["different"]]
        print(f"{name:7}",*(f"{100*x:5.1f}" for x in values))
for key,title in [("v60_seeds","V60 · 10 сидов"),("new_seeds","Ещё 30 сидов")]:
    table(title,{k:v[key] for k,v in report["probes"].items()})
table("Другие темы · те же 40 сидов",report["extra"])
table("Другие темы · новые 40 сидов",report["holdout"])
''')
    cells[3] = cell("markdown","""
## Совпадение блоков после сброса следа
Слева или справа от новой фразы при обучении стояли знакомые фразы своей
или чужой темы. Сравнивай пары столбцов. Последний столбец таблицы измеряет
ложные совпадения разных синтетических классов. Время покоя включает 100 000
переходов и для both затухание одного банка за десять тактов.
""")
    src = "".join(cells[4]["source"]).split("for side,title")[0]
    cells[4] = cell("code",src+'''
for group,title in [("probes","Исходные темы"),("extra","Другие темы")]:
    for side,label in [("left","слева"),("right","справа")]:
        bars(title+" · "+label+", %",[(m+tag,100*r["avg"][key]["novel"])
            for m,r in report[group].items()
            for key,tag in [(side," свой"),("shuffled_"+side," чужой")]])
print("12 повторов и 12 тактов покоя · состояние первого победителя")
trace=report["dynamics"]["both"]
j=trace[0]["winner"]
print("Шаг  Блок  Усталость  Облегчение")
for p in trace:
    print(f'{p["t"]:3} {str(p["winner"]):>5} {p["fatigue"][j]:10.3f} {p["facilitation"][j]:10.3f}')
''')
    for i in range(5,10):
        src = "".join(cells[i]["source"]).replace("60","61")
        src = src.replace('variant="D",shift=2,beta=.65','regime="both"')
        src = src.replace('variant="D"','regime="both"').replace("variant=variant","regime=regime")
        if i==5:
            src = src.replace("По умолчанию mixed.", "По умолчанию int4_sr.")
            src+='\nДля новой сессии вызови start(regime="both"). traces() показывает состояние банка.\n'
        cells[i] = cell(cells[i]["cell_type"],src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v61.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

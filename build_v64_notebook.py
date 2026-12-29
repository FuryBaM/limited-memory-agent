"""Kaggle CPU notebook for V64."""
import json
from build_v63_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V64 · Фоновый шум
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All.
Скачай mara_v64.json. Сравниваем 40 сидов после 12 000 тактов покоя.
Off отключает шум чанков. Seeded и adaptive используют общие случайные числа.
Entropy подмешивает 64 бита раз в 64 такта. Счётчики покажут источник.
""")
    src = "".join(cells[1]["source"]).replace("mara63-","mara64-")
    src = src.replace('folder / "diagnose_v63.py"', 'folder / "diagnose_v64.py"')
    src = src.replace('"diagnose_v63.py",','"diagnose_v64.py","diagnose_v63.py",')
    src = src.replace('"diagnose_v63",','"diagnose_v64","diagnose_v63",')
    cells[1] = cell("code",src.replace("from diagnose_v63","from diagnose_v64"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from diagnose_v64 import sweep
report = evaluate()
out = work / "mara_v64.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Тактов/с",report["timing"]["ticks_s"])
print("Получено слов по 64 бита",report["sources"])
rows = report["summary"]
print("Режим · 2 шага, % · ничьи → победы / ошибки · осталось ничьих · слабый импульс, %")
for name,r in rows.items():
    p=r["chain"]
    print(f'{name:16} {100*p["hit"]:5.1f} {p["rescued"]:4} / {p["false"]:4} {p["ties"]:5} {100*r["weak"]["hit"]:6.2f}')
def replay(path="mara_v64.json"):
    saved = json.loads((work/path).read_text(encoding="utf8"))
    result = sweep([],replay=saved)
    return all(saved[k]==v for k,v in result.items())
''')
    cells[3] = cell("markdown","""
## Как читать результаты
Ничья даёт половину балла. Сравнивай число выигранных и проигранных ничьих.
В слабой пробе сравниваем одинаковый шум с импульсом 0,1 и без него.
Горизонтальная ось показывает номер уровня амплитуды, первый уровень без шума.
Функция replay() повторяет численный опыт из JSON без нового обращения к RDSEED.
""")
    src = "".join(cells[4]["source"]).split("for reps,arms")[0]
    src = src.replace("for j in range(5):","for j in range(len(x)):").replace("369*j/4","369*j/(len(x)-1)").replace("{x[-1]*j/4:g}","{j}")
    src = src.replace("k*top:g","45+k*(top-45):g").replace("120*y/top","120*(y-45)/(top-45)")
    cells[4] = cell("code",src+'''
print("Уровни", [0]+list(report["levels"]))
for key,title in [("chain","Два шага"),("weak","Слабый импульс")]:
    plot(title+" · балл, %",range(6),
         {m:[100*rows["off"][key]["hit"]]+[100*rows[f"{m}_{x:g}"][key]["hit"] for x in report["levels"]]
          for m in ("seeded","entropy","adaptive")},75)
print("Фоновая активность при амплитуде 0,03")
for m in ("seeded","entropy","adaptive"):
    print(m,{k:round(v,5) for k,v in rows[m+"_0.03"]["activity"].items()})
''')
    for i in range(5,10):
        src = "".join(cells[i]["source"]).replace("63","64")
        if i==5:
            src+='\nstart(mode="entropy", amplitude=0.03) создаёт новое ядро. links() показывает текущую активность.\n'
        if i==6:
            src = src.replace('regime="both"):', 'regime="both", mode="adaptive", amplitude=.03):')
            src = src.replace('regime=regime)', 'regime=regime, mode=mode, amplitude=amplitude)')
        cells[i] = cell(cells[i]["cell_type"],src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v64.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

"""Kaggle CPU bootstrap and V55 comparative timings."""
import json
from build_v54_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V55 · SIMD и полный цикл обучения
CPU · Run All · Internet и GITHUB_TOKEN. Ноутбук соберёт libmara через C++17.
Проверяются доступные процессору варианты. Время измерено по одному потоку CPU.
В коротком тесте массивы уже подготовлены. В диалоге ядро обрабатывает две реплики
с обучением и семь модельных секунд покоя. Каждая версия получает одинаковый опыт.
""")
    src = "".join(cells[1]["source"]).replace("diagnose_v54","diagnose_v55").replace("mara54-","mara55-")
    src = src.replace('from diagnose_v55 import evaluate, fresh, status',
                      'from diagnose_v55 import evaluate, fresh, status, available, select, NAMES\nprint("Доступны", available(), "Выбран", NAMES[select("auto")])')
    cells[1] = cell("code",src)
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v55.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Автовыбор", report["selected"])
for n,row in report["benchmark"].items():
    print(n,"весов ·",row["bytes"],"байт")
    for name,t in row["us"].items():
        print(f'  {name:7} {t:9.2f} мкс  ×{row["speedup"][name]:.2f}')
print("Медиана · мс на реплику / цикл · различия с V54 по ответам и состояниям памяти")
for name,s in report["summary"].items():
    print(f'{name:7} {s["hear_us"]/1000:.3f} / {s["cycle_us"]/1000:.3f}   {s["different"]}/{s["turns"]}   {s["state_mismatch"]}/{len(report["trials"])}')
''')
    cells[3] = cell("markdown", """
## Сколько даёт SIMD
Первый график показывает ускорение готовых битовых плоскостей относительно scalar V55.
Затем показана стоимость реплики и полного цикла. V54 служит контролем.
Скалярная V55 тоже использует нативное обновление матрицы.
Ускорения считаются как медиана отношений для парных измерений. Значение выше 1 означает выигрыш.
""")
    cells[4] = cell("code", '''
def bars(title,rows):
    print(title)
    top=max(v for label,v in rows) or 1
    height=32*len(rows)+8
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 {height}" font-family="sans-serif" font-size="14">',
       f'<rect width="480" height="{height}" fill="white"/>']
    for i,(label,v) in enumerate(rows):
        y=6+i*32
        w=245*v/top
        color="#13785f" if label.endswith(report["selected"]) else "#3766aa"
        p.append(f'<text x="5" y="{y+16}">{label}</text><rect x="142" y="{y}" width="{w}" height="22" fill="{color}"/><text x="{149+w}" y="{y+16}">{v:.2f}</text>')
    display(SVG("".join(p)+"</svg>"))
bars("Ускорение, раз",[(f"{int(n)//1000}k · {name}", row["speedup"][name])
    for n,row in report["benchmark"].items() for name,t in row["us"].items()])
for key,title in (("hear_us","Реплика, мс"),("cycle_us","Цикл, мс")):
    bars(title, [(name,s[key]/1000) for name,s in report["summary"].items()])
def idle_share(name):
    rows=[r for t in report["trials"] for r in t["results"][name]]
    return 100*(1-2*sum(r["hear_us"] for r in rows)/sum(r["cycle_us"] for r in rows))
bars("Доля CPU на моделирование покоя, %", [(name,idle_share(name)) for name in report["summary"]])
for key,title in (("hear_speedup","Реплики относительно V54"),("cycle_speedup","Полный цикл относительно V54")):
    bars(title, [(name,s[key]) for name,s in report["summary"].items()])
''')
    for i in (5,6):
        src = "".join(cells[i]["source"]).replace("state54","state55").replace("Core54","Core55").replace("dialogue54","dialogue55")
        cells[i] = cell(cells[i]["cell_type"], src)
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v55.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n", encoding="utf8")

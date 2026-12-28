"""Mobile Kaggle notebook for paired V55/V56 rest benchmarks."""
import json
from build_v55_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V56 · Моделирование покоя в C++
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All.
Проверяем 4 набора слов в mixed и на трёх потоках округления int4_sr.
Сначала идут 80 секунд покоя. В каждом из 12 измерений две реплики и 7 секунд покоя.
V55 и V56 получают один и тот же опыт. В отчёт входят ответы и сверка состояния.
""")
    src = "".join(cells[1]["source"]).replace("diagnose_v55","diagnose_v56").replace("mara55-","mara56-")
    cells[1] = cell("code", src)
    src = "".join(cells[2]["source"]).split('for n,row')[0].replace('v55','v56')
    cells[2] = cell("code", src+'''
for name,s in report["summary"].items():
    print(name, "· отличий в ответах",s["different"],"из",s["turns"])
    print("Расхождения состояния",s["state_mismatch"],"из",13*len(report["trials"]))
    print("Макс. отклонение энергии, ошибки или активации",s["max_delta"])
    print(f'Покой ×{s["rest_speedup"]:.2f}   Цикл ×{s["cycle_speedup"]:.2f}')
''')
    cells[3] = cell("markdown", """
## Время одного потока CPU
Покой включает подготовку данных и возврат в Python. Цикл включает также обе реплики.
Ускорение относительно V55 вычисляется как медиана отношений по одинаковым парам.
Scalar выполняет нативный расчёт без явного SIMD. Автовыбор зависит от процессора.
""")
    bars = "".join(cells[4]["source"]).split('bars("Ускорение')[0]
    cells[4] = cell("code", bars+'''
for key,title in (("hear_us","Одна реплика, мс"),("rest_us","Покой, мс"),("cycle_us","Цикл, мс")):
    bars(title, [(name,s[key]/1000) for name,s in report["summary"].items()])
for key,title in (("rest_speedup","Ускорение покоя"),("cycle_speedup","Ускорение цикла")):
    bars(title, [(name,s[key]) for name,s in report["summary"].items()])
''')
    for i in (5,6):
        src = "".join(cells[i]["source"]).replace("state55","state56").replace("Core55","Core56").replace("dialogue55","dialogue56")
        cells[i] = cell(cells[i]["cell_type"], src)
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v56.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n", encoding="utf8")

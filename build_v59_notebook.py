"""Paired native V58/V59 measurements on Kaggle CPU."""
import json
from build_v58_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V59 · INT4 и векторная динамика
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All.
Сравниваем 100 000 переходов на одном потоке. Один прогрев и семь интервалов
по десять тактов. Порядок режимов меняется. Время по часам включает нативное ядро.
Начальная упаковка, копирование стенда, шум, сверка и реплики за пределами таймера.
""")
    src = "".join(cells[1]["source"]).replace("mara58-","mara59-")
    src = src.replace('folder / "diagnose_v58.py"', 'folder / "diagnose_v59.py"')
    src = src.replace('"diagnose_v58.py",','"diagnose_v59.py","diagnose_v58.py",')
    src = src.replace('"diagnose_v58",','"diagnose_v59","diagnose_v58",')
    cells[1] = cell("code",src.replace("from diagnose_v58","from diagnose_v59"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v59.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Режим · мс/такт · тактов/с · минимум · ускорение к V58")
rows59 = report["timings"]["results"]
for name,r in rows59.items():
    print(f'{name:8} {r["ms"]:6.2f} {r["ticks_s"]:7.2f} {r["worst"]:7.2f} ×{r["speedup"]:.2f}')
''')
    cells[3] = cell("markdown","""
## Как читать сравнение
V58, packed и pade используют автоматический выбор инструкций.
Packed меняет хранение, поиск входов и математику векторов. Pade добавляет
динамику FP32 с приближённым tanh. Варианты с названием процессорных инструкций
и scalar дополнительно исключают нулевой импульс при нулевой активности.
Состояния этих вариантов сравниваются побитово после каждого интервала.
В диалоге проверяем 96 ответов, включая 48 прогнозов продолжения.
""")
    src = "".join(cells[4]["source"]).split('t=report["timings"]')[0]
    cells[4] = cell("code",src+'''
bars("Тактов/с", [(k,v["ticks_s"]) for k,v in rows59.items()])
for k,s in report["summary"].items():
    print(k,"· различий",s["different"],"из",s["turns"],"· попаданий",s["hits"],"из",s["turns"]//2)
print("Макс. ошибка tanh",report["tanh"][report["selected"]]["max_abs"])
print("INT8 · смена победителя и максимальное изменение сходства",report["chunks"])
''')
    for i in range(5,len(cells)):
        src = "".join(cells[i]["source"]).replace("state58","state59").replace("Core58","Core59").replace("dialogue58","dialogue59")
        cells[i] = cell(cells[i]["cell_type"],src.replace("bank58","bank59").replace("Chunks58","Chunks59"))
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v59.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

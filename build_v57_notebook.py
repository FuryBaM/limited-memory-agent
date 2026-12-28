"""Kaggle CPU benchmark and isolated online chunk probe."""
import json
from build_v56_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V57 · Двойной буфер и блоки INT4
Kaggle CPU · Internet + GITHUB_TOKEN · Run All.
Каждый замер работает в отдельном процессе. На 100 000 связей потребуется несколько минут.
Один прогрев и три интервала по 10 тактов. Графики показывают время нативного
расчёта с заранее подготовленным шумом. Загрузка реплик и подготовка входа исключены.
""")
    src = "".join(cells[1]["source"]).replace("diagnose_v56","diagnose_v57").replace("mara56-","mara57-")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v57.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
for t in report["trials"]:
    print(t["n"],t["precision"],"· тактов/с · пик МиБ · ускорение · паритет")
    for name in ("v56","double","blocked","combined","scalar"):
        if name in t["results"]:
            r=t["results"][name]
            print(f'{name:9} {r["ticks_s"]:8.2f} {r["rss_mib"]:6.1f} ×{r["speedup"]:.2f} {r["identical"]}')
''')
    cells[3] = cell("markdown", """
## Скорость и точность
Double меняет местами два массива активности. Blocked обрабатывает 16 переходов за раз.
Combined совмещает оба метода. Все четыре режима используют один автовыбор SIMD.
Scalar повторяет Combined без явных SIMD-инструкций. Цель реального времени для самого
ядра составляет 10 тактов/с. Пик RSS включает интерпретатор и входные массивы.
""")
    bars = "".join(cells[4]["source"]).split('for key,title')[0].replace('label.endswith(report["selected"])','label.endswith("combined")')
    cells[4] = cell("code",bars+'''
for t in report["trials"]:
    bars(f'{t["n"]} · {t["precision"]} · ускорение к V56',[(k,t["results"][k]["speedup"])
         for k in ("v56","double","blocked","combined","scalar") if k in t["results"]])
print("8 блоков INT4 · 6 скрытых групп · 10 сидов · 120 новых примеров на сид")
for phase in ("before","after"):
    c=report["chunks"][phase]
    print(phase, "блоков активно",c["active"])
    bars("Доля пар в одном блоке, %", [("Похожие",100*c["same"]), ("Разные",100*c["different"])])
print("Русские фразы · совпадения с примерами своей и чужих тем, %")
for phase in ("before","after"):
    bars(phase,[(label,100*v) for label,v in zip(("Общее слово","Другие темы","Новые слова","Другие темы"), report["text"][phase])])
print("Три примера для обучения и два для проверки")
for row in report["text"]["phrases"]:
    print(", ".join(row[:3]),"→",", ".join(row[3:]))
''')
    for i in (5,6):
        src = "".join(cells[i]["source"]).replace("state56","state57").replace("Core56","Core57").replace("dialogue56","dialogue57")
        cells[i] = cell(cells[i]["cell_type"],src)
    cells.append(cell("markdown","""
## Свои примеры
Выполняй `chunk("фраза")` для обучения и `chunk("фраза", False)` для проверки.
Здесь отдельный банк из восьми блоков, общий для этой пробы. Он получает векторы
текстового проектора Мары. Номер блока и сходство до обновления видны ниже.
Банк не влияет на ответы, не входит в save() и сбрасывается при повторном запуске ячейки.
"""))
    cells.append(cell("code",'''
from mara.chunks57 import Chunks
from mara.dialogue51 import HypothesisField
bank57 = Chunks()
def chunk(text, learn=True):
    vector = clock49.call(lambda core: HypothesisField(core,"A",text).encode(text))
    i,sim = bank57.respond(vector,learn)
    print("Блок",i,"· сходство",round(sim,3))
'''))
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v57.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

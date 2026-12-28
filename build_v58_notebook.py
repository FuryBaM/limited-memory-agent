"""CPU Kaggle notebook for sparse INT4 rest."""
import json
from build_v57_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V58 · Разреженный покой INT4
CPU · Internet и секрет GITHUB_TOKEN · Run All.
Измеряем 7 интервалов по 10 тактов после прогрева. Цель — более 10 тактов/с.
Время включает конкуренцию, пластичность и округление в C++. Внешний шум подготовлен
заранее. Обработка реплик и подготовка таблицы связей измерением не охвачены.
""")
    src = "".join(cells[1]["source"]).replace("diagnose_v57","diagnose_v58").replace("mara57-","mara58-")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v58.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print(report["selected"],"· тактов/с по часам · минимум по интервалам · пик процесса МиБ")
for t in report["timings"]:
    print(f'{t["n"]:6} {t["wall_ticks_s"]:8.2f} {t["worst_ticks_s"]:8.2f} {t["peak_mib"]:7.1f}')
    for k in ("winners","skipped","writes"):
        print(k,round(sum(x[k] for x in t["samples"])/len(t["samples"])/10,1),"на такт")
''')
    cells[3] = cell("markdown","""
## Проверка поведения
V57 служит контролем. SR4 меняет округление, sparse дополнительно ограничивает
пластичность победителями. V58 вводит ещё два такта торможения.
Проверяем по 12 пар реплик на четырёх сидах при смене продолжения.
Пик памяти относится ко всему процессу ноутбука.
""")
    src = "".join(cells[4]["source"]).split('for t in report')[0]
    cells[4] = cell("code",src+'''
t=report["timings"][-1]
bars(f'{t["n"]} связей · тактов/с', [("Цель",10)]+[(str(i+1),10000/r["wall_ms"]) for i,r in enumerate(t["samples"])])
for name,s in report["summary"].items():
    print(name,"· отличий",s["different"],"из",s["turns"],"· попаданий",s["hits"],"из",s["turns"]//2)
bars("Средняя ошибка прогноза",[(k,v["mean_error"]) for k,v in report["summary"].items()])
''')
    for i in range(5,len(cells)):
        src = "".join(cells[i]["source"]).replace("state57","state58").replace("Core57","Core58").replace("dialogue57","dialogue58")
        src = src.replace('precision="mixed"','precision="int4_sr"').replace('from mara.chunks57 import Chunks','from mara.dialogue58 import Chunks58')
        src = src.replace("bank57","bank58").replace("= Chunks()","= Chunks58()")
        cells[i] = cell(cells[i]["cell_type"],src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v58.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

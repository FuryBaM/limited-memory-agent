"""V53 CPU precision comparison and independent live learner."""
import json
from build_v52_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V53 · Сколько бит нужно памяти
Run All · CPU · Internet и GITHUB_TOKEN. 16 словарей × 7 форматов.
Два процесса, расчёт может занять несколько минут. Сначала X → Y и A → B → C → D.
После 80 секунд покоя проверяем A → B в отдельной копии. В reverse шесть раз
показываем A → Y, затем шесть раз A → D. В stable все 12 показов A → D.
В каждом формате округляем с первой записи. mixed хранит матрицы поправок
в INT4, а векторы исходного сигнала, гипотез и торможения в FP16.
Физиология, скалярные веса и вычисления остаются в обычной точности Python.
""")
    code = "".join(cells[1]["source"]).replace("diagnose_v52","diagnose_v53")
    code = code.replace('"diagnose_v53.py", "diagnose_v49.py"', '"diagnose_v53.py", "diagnose_v52.py", "diagnose_v49.py"')
    cells[1] = cell("code", code.replace('"diagnose_v53", "dual_v9"', '"diagnose_v52", "diagnose_v53", "dual_v9"'))
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v53.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
n = len(report["pairs"])
print("Формат  байты  A→B  верно Y / D / stable")
for name,s in report["summary"].items():
    v = s["reverse"]["correct"]
    print(f'{name:8} {s["reverse_bytes"]:5.0f}  {round(n*s["recall"]):2}   {round(n*sum(v[:6])):2} / {round(n*sum(v[6:])):2} / {round(n*sum(s["stable"]["correct"])):3}')
print("Байты четырёх полей NEXT с масштабами после reverse. Объекты Python и снимки сюда не входят.")
print("Средние веса после отдыха для C, D и постороннего Y")
for name,s in report["summary"].items():
    print(f'{name:8}', *(round(s[key],6) for key in ("near","far","unrelated")))
positive = [p for p in report["pairs"].values() if p["fp32"]["far"] > 0]
print("Сохранили ненулевой вес D после отдыха из",len(positive),"случаев FP32")
for name,s in report["summary"].items():
    print(f'{name:8}',sum(p[name]["far"]>0 for p in positive),
          "вес после возврата",round(s["reverse"]["activity"][-1],6))
print("Отличия от FP32 · ответы / среднее |Δ веса D| / среднее |Δ ошибки|")
for name in report["summary"]:
    points = [(u,v) for pair in report["pairs"].values() for case in ("reverse","stable")
              for u,v in zip(pair["fp32"][case],pair[name][case])]
    turns = [(u,v) for u,v in points if "answer" in u]
    print(f'{name:8}',sum(u["answer"]!=v["answer"] for u,v in turns),"/",len(turns),
          round(sum(abs(u["activity"]-v["activity"]) for u,v in points)/len(points),6),
          round(sum(abs(u["error"]-v["error"]) for u,v in turns)/len(turns),6))
''')
    cells[3] = cell("markdown", """
## Смена продолжения
Точка 6 соответствует началу возврата к D. Вес D и торможение измеряются
после семисекундной паузы, ошибка прогноза до следующего обновления.
На графиках FP32 служит общей точкой сравнения. int4_sr — стохастическое округление.
""")
    plot = "".join(cells[4]["source"]).split('rev = report')[0]
    plot = plot.replace('"#018055"', '"#018055","#773cb4"').replace('50+j*140','32+j*117')
    cells[4] = cell("code", plot+'''
for metric,title in (("activity","Вес D"),("inhibition","Торможение"),("error","Ошибка прогноза")):
    for group in (("fp32","fp16","int8","mixed"),("fp32","int4","int4_sr","fp4")):
        plot(title, {name:report["summary"][name]["reverse"][metric] for name in group})
''')
    for i in (5,6):
        src = "".join(cells[i]["source"]).replace("state52","state53").replace("Core52","Core53").replace("dialogue52","dialogue53")
        src = src.replace("def start(path=None):", 'def start(path=None, precision="mixed"):').replace("else fresh()", "else fresh(precision=precision)")
        cells[i] = cell(cells[i]["cell_type"], src)
    cells[5]["source"] += ['\nПо умолчанию mixed. start(precision="fp4") создаёт новое ядро. При загрузке формат берётся из файла.\n']
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v53.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n", encoding="utf-8")

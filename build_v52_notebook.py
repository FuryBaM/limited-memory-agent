"""V52 paired reversal notebook for Kaggle CPU."""
import json
from build_v51_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V52 · Приобретённое торможение
CPU · Run All · Internet и GITHUB_TOKEN. На каждом из 16 сидов Мара видит
X → Y и A → B → C → D, затем отдыхает 80 секунд. V51 и V52 получают один снимок.
В reverse показываем A → Y шесть раз, затем A → D шесть раз. В stable все 12 раз
даём A → D. Интервал после каждой пары составляет 7 секунд. Смена известна только стенду.
""")
    cells[1] = cell("code", "".join(cells[1]["source"]).replace("diagnose_v51","diagnose_v52"))
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v52.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
for case, arms in report["summary"].items():
    for name, s in arms.items():
        print(case, name, "вес D после 5, 6, 9, 12 показов",
              [round(s["activity"][i],5) for i in (5,6,9,12)])
        for i in (0,6):
            correct, silent = [round(sum(s[k][i:i+6])*len(report["pairs"])) for k in ("correct","silent")]
            print("Показы",i+1,"–",i+6,"верно",correct,"тишина",silent,
                  "ошибки",6*len(report["pairs"])-correct-silent)
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Что осталось от догадки A → D
Горизонтальная ось показывает число завершённых показов. Первые шесть в reverse
опровергают догадку. С точки 6 начинаются подтверждения. E и A измеряем после паузы.
Торможение I относится к исходной записи C → D, веса E и A суммируются по всем путям к D.
На последнем графике ошибка измерена до обновления по очередному исходу.
""")
    plot = "".join(cells[4]["source"]).split('plot("Покой')[0]
    cells[4] = cell("code", plot+'''
rev = report["summary"]["reverse"]
v = rev["v52"]
plot("Возврат догадки D · reverse", {"V51":rev["v51"]["activity"], "E V52":v["excitation"], "A V52":v["activity"]})
plot("Торможение исходной связи · V52", {case: arms["v52"]["inhibition"] for case,arms in report["summary"].items()})
plot("Без опровержений · stable", {name:s["activity"] for name,s in report["summary"]["stable"].items()})
plot("Ошибка прогноза · reverse", {name:s["error"] for name,s in rev.items()})
''')
    for i in (5,6):
        source = "".join(cells[i]["source"]).replace("state51","state52").replace("Core51","Core52").replace("dialogue51","dialogue52")
        cells[i] = cell(cells[i]["cell_type"], source)
    cells[6]["source"] += ['\n', 'def signals(text, sid="A"):\n',
                           '    return clock49.call(Core52.signals, text, sid)\n']
    cells[7] = cell("code", '''
# Запустите один раз без комментариев. В отдельной ячейке повторяйте
# print(signals("Барсик")) для чтения текущих весов без внешнего воздействия.
# for word in ("Барсик", "плавать", "вода", "река"):
#     ask(word)
# print(signals("Барсик"))
''')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v52.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n", encoding="utf-8")

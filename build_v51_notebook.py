"""CPU notebook with a private repository bootstrap and an independent live core."""
import json
from build_v50_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V51 · Гипотезы в покое
CPU · Run All · Internet и GITHUB_TOKEN. Каждый из 16 словарей содержит две
раздельные цепочки A → B → C → D и X → Y. После 80 секунд покоя сравниваем
одинаковые копии. В keep оставляем гипотезы, в erase стираем их один раз.
Затем Мара наблюдает A → C (near), A → D (confirm) или A → Y (refute).
Каждый сценарий стартует заново с одной и той же сохранённой памяти.
""")
    code = "".join(cells[1]["source"]).replace("diagnose_v50", "diagnose_v51")
    code = code.replace("from diagnose_v49 import fresh, status\nfrom diagnose_v51 import evaluate",
                        "from diagnose_v51 import evaluate, fresh, status")
    cells[1] = cell("code", code)
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v51.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
print("Средние затраты на изменение гипотез за отдых", round(report["cost"],5))
print("Средний вес C, D, Y после отдыха", [round(x,4) for x in report["rest"][-1]])
for case, arms in report["summary"].items():
    for arm, s in arms.items():
        print("Первый верный ответ по сидам", s["first"])
        print(case, arm, "ошибка первого прогноза", round(s["error"][0],4),
              "верно по показам", [round(x*len(report["pairs"])) for x in s["correct"]],
              "тишина", s["silent"])
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Возникновение и проверка догадки
Первый график показывает вес продолжений для A за время покоя. Далее по горизонтали
число полученных показов. Ошибку считаем до обучения, включая тишину.
В refute отслеживаем, как меняется вес D при наблюдении Y. Веса гипотез не являются вероятностями.
""")
    cells[4] = cell("code", '''
def plot(title, series, start=0):
    print(title)
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 192" font-family="sans-serif" font-size="13">',
         '<rect width="500" height="192" fill="white"/>']
    top = max(.01,max(map(max,series.values())))*1.05
    for y in (0,.5,1):
        p.append(f'<path d="M50 {142-132*y}h430" stroke="#ccd4db"/><text x="1" y="{146-132*y}">{top*y:.3f}</text>')
    n = len(next(iter(series.values())))-1
    for i in range(0,n+1,max(1,round(n/5))):
        p.append(f'<text x="{45+430*i/n}" y="159">{i+start}</text>')
    for j,((label,values),col) in enumerate(zip(series.items(),("#065aa6","#bd4011","#018055"))):
        pts = " ".join(f"{50+i*430/n},{142-132*v/top}" for i,v in enumerate(values))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-dasharray="{10-j*2} {j*2}" stroke-width="2"/>')
        p.append(f'<text x="{50+j*140}" y="182" fill="{col}">{label}</text>')
    display(SVG("".join(p)+"</svg>"))
plot("Покой, секунды", dict(zip(("C","D","Y"),zip(*report["rest"]))),1)
for case, arms in report["summary"].items():
    plot(case+" · ошибка прогноза", {arm:s["error"] for arm,s in arms.items()})
plot("Вес D после внешних наблюдений", {case: report["summary"][case]["keep"]["guess"]
                                       for case in ("confirm","refute")})
''')
    for i in (5,6):
        source = "".join(cells[i]["source"]).replace("state49","state51").replace("Core49","Core51").replace("dialogue49","dialogue51")
        cells[i] = cell(cells[i]["cell_type"], source)
    cells[6]["source"] += ['\n', 'def guesses(text, sid="A"):\n',
                           '    return clock49.call(Core51.hypotheses, text, sid)\n']
    cells[7] = cell("code", '''
# Снимите комментарии для отдельного опыта. Повторяйте только последнюю строку,
# чтобы следить за догадками в тишине без подачи нового сигнала.
# for word in ("Барсик", "плавать", "вода", "река"):
#     ask(word)
# print(guesses("Барсик"))
''')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v51.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n", encoding="utf-8")

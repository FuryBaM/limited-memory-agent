"""Paired V50 experiment. Interactive cells use the unchanged V49 learner."""
import json
from build_v49_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V50 · Польза внутренней активности
Разрешите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU.
16 разных словарей, четыре копии одной памяти для каждого словаря, 80 секунд модельного отдыха.
active — полная динамика, off — поле отключено. matched — поле отключено с затратами active.
fixed — внутренние веса зафиксированы с теми же затратами.
После отдыха все копии используют обычное ядро V49.
""")
    code = "".join(cells[1]["source"])
    code = code.replace('folder / "diagnose_v49.py"', 'folder / "diagnose_v50.py"')
    code = code.replace('"diagnose_v49.py"]', '"diagnose_v50.py", "diagnose_v49.py"]')
    code = code.replace('"diagnose_v49", "dual_v9"', '"diagnose_v49", "diagnose_v50", "dual_v9"')
    cells[1] = cell("code", code.replace("from diagnose_v49 import evaluate, fresh, status",
                                          "from diagnose_v49 import fresh, status\nfrom diagnose_v50 import evaluate"))
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v50.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
for arm, s in report["summary"].items():
    print(arm, "энергия после отдыха", round(s["rest"]["energy"],3),
          "затраты поля", round(s["rest"]["field_cost"],3))
    for name in ("bridge","conflict","transfer","unsupported"):
        t = s[name]
        if name == "unsupported":
            print(name, "ложные ответы", t["wrong"], "тишина", t["silent"])
        else:
            print(name, "верно", t["correct"], "ошибки", t["wrong"], "тишина", t["silent"])
    print("Два верных подряд", s["change"]["solved"], "из", len(report["pairs"]))
for control, rows in report["active_vs"].items():
    print("active против", control, " | лучше / равно / хуже")
    for name, scores in rows.items():
        print(name, *scores.values())
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Смена выученной связи
По горизонтали — число предыдущих показов нового продолжения.
Ошибка измеряется по прогнозу до добавления очередного наблюдения, включая молчание.
В unsupported ожидается тишина. Любой ответ на такую пробу учитывается как ложная ассоциация.
""")
    cells[4] = cell("code", '''
for metric, title in (("hits","Доля правильных ответов"), ("mean_error","Средняя ошибка прогноза")):
    print(title)
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 192" font-family="sans-serif" font-size="13">',
         '<rect width="500" height="192" fill="white"/>']
    for y in (0,.5,1):
        p.append(f'<path d="M26 {142-132*y}h450" stroke="#ccd4db"/><text x="1" y="{146-132*y}">{y:g}</text>')
    for i in range(0,17,4):
        p.append(f'<text x="{21+450*i/16}" y="159">{i}</text>')
    for j,(arm,col) in enumerate(zip(("active","off","matched","fixed"),("#065aa6","#bd4011","#018055","#7d34b2"))):
        values = report["summary"][arm]["change"][metric]
        scale = len(report["pairs"]) if metric=="hits" else 1
        pts = " ".join(f"{26+i*450/16},{142-132*v/scale}" for i,v in enumerate(values))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-dasharray="{10-j*2} {j*2}" stroke-width="2"/>')
        p.append(f'<text x="{30+j*115}" y="182" fill="{col}">{arm}</text>')
    display(SVG("".join(p)+"</svg>"))
''')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v50.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n",
                                             encoding="utf-8")

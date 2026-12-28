"""CPU notebook for V47. No external models."""
import json
from build_v46_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V47 · Внутренние сигналы
Включите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU, веса не нужны.
Сравниваем одинаковые входы с модуляцией и без неё. Точность среди ответов и молчание учитываем отдельно.
Названия нейромедиаторов обозначают условные сигналы модели. Реальных концентраций здесь нет.
""")
    code = "".join(cells[1]["source"])
    code = code.replace('folder / "diagnose_v46.py"', 'folder / "diagnose_v47.py"')
    code = code.replace('"diagnose_v46.py", "diagnose_v45.py"', '"diagnose_v47.py", "diagnose_v45.py"')
    code = code.replace('"diagnose_v46", "dual_v9"', '"diagnose_v46", "diagnose_v47", "dual_v9"')
    cells[1] = cell("code", code.replace("from diagnose_v46 import evaluate, fresh",
                                         "from diagnose_v47 import evaluate, fresh, state"))
    cells[2] = cell("code", '''
from IPython.display import FileLink, display
report = evaluate()
out = work / "mara_v47.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
for mode in ("control", "modulated"):
    print(mode, "| верно | ошибка | тишина | средняя стоимость")
    for kind in ("stable", "random"):
        r = report[mode][kind]
        print(kind, r["correct"], r["wrong"], r["silent"], round(r["mean_cost"], 4))
    print("Задержки", report[mode]["delayed"])
    print("Смена сигнала A → B → A, шаг | surprise | η | прогресс")
    for i in (9, 10, 11, 19, 20, 21, 29):
        r = report[mode]["reversal"][i]
        print(i, *[round(r[k], 3) for k in ("surprise", "eta", "progress")])
for key in ("payoff", "loss"):
    print(key, "RPE", report[key]["after"]["rpe"])
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Нагрузка и покой
Первые 48 ходов — неоднозначные продолжения, затем 24 такта покоя. Ось Y показывает значения от 0 до 1.
""")
    cells[4] = cell("code", '''
from IPython.display import SVG
data = report["modulated"]["recovery"]
parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" font-family="sans-serif" font-size="13">',
         '<rect width="760" height="300" fill="#ffffff"/><rect x="510" y="30" width="240" height="210" fill="#eff6ff"/>',
         '<text x="35" y="20">Нагрузка</text><text x="520" y="20">Покой</text>']
for y in (0, .5, 1):
    parts.append(f'<path d="M30 {240-210*y}h720" stroke="#ccd4db"/><text x="2" y="{244-210*y}">{y:g}</text>')
for i,(key,color) in enumerate([("energy","#0369a1"),("cortisol","#c2410c"),("adenosine","#7c3aed"),
                                 ("sleep_depth","#047857"),("noradrenaline","#a21caf")]):
    pts = " ".join(f"{35+j*10},{240-210*r[key]}" for j,r in enumerate(data))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
    parts.append(f'<text x="{40+i*140}" y="275" fill="{color}">{key}</text>')
display(SVG("".join(parts)+"</svg>"))
''')
    cells[5] = cell("markdown", """
## Свободный опыт
Создайте новое ядро следующей ячейкой. ask("Привет") показывает прогноз следующей реплики.
После ответа outcome(1, 0) или outcome(0, 1) передаёт пользу и вред по разовому токену.
Для опыта без награды достаточно ask(). rest(12) даёт 12 тактов покоя.
Сохранение — chat_core.save("state47.json").
""")
    cells[6] = cell("code", '''
chat_core = fresh()

def status():
    print({k:round(v, 3) for k,v in state(chat_core).items() if type(v) is float})

def ask(text, sid="A"):
    turn = chat_core.hear(text, sid)
    print("Мара", turn.text or "…", turn.source)
    for m in turn.measurements:
        print(m)
    status()

def outcome(benefit, harm, sid="A"):
    token = chat_core.action_token(sid)
    if token is None:
        print("Нет незакрытого действия")
        return
    chat_core.outcome(sid, token, benefit, harm)
    status()

def rest(n=6):
    for _ in range(n):
        chat_core.tick_idle()
    status()
''')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v47.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n",
                                             encoding="utf-8")

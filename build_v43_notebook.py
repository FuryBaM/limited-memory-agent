"""Generate the CPU notebook for the common expectation kernel."""
import json
from build_v42_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V43 · Знакомость и ожидание
Включите Internet и разрешите чтение GITHUB_TOKEN для загрузки приватного кода.
Run All работает на CPU. Модели и ручная награда не нужны.
Сначала проверяем факты, последовательности и векторный вход с переменным исходом.
Свободный диалог начинается в отдельной пустой памяти.
""")
    bootstrap = "".join(cells[1]["source"]).replace("diagnose_v42", "diagnose_v43")
    bootstrap = bootstrap.replace('("diagnose_v43", "mara")',
                                  '("diagnose_v42", "diagnose_v43", "dual_v9", "mara")')
    cells[1] = cell("code", bootstrap.replace('"diagnose_v43.py"]', '"diagnose_v43.py", "diagnose_v42.py"]'))
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG

report = evaluate()
out = work / "mara_v43.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def num(x):
    return "  —  " if x is None else f"{x:.3f}"

def show(row):
    print(row["prompt"], "→", repr(row["text"]))
    for m in row["measurements"]:
        print(m["channel"], "F", num(m["familiarity"]), "C", num(m["confidence"]),
              "S", num(m["surprise"]), "η", num(m["eta"]))

print("Без compose из V42", report["transfer"], report["randomized"])
for group in ("facts", "sequence"):
    for row in report[group]:
        show(row)
for row in report["similarity"]:
    print("cos", num(row["cosine"]), "F", num(row["familiarity"]), "C", num(row["confidence"]))
for key, row in report["rivalry"].items():
    print(key, "F", num(row["familiarity"]), "C", num(row["confidence"]))

chart = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 304" font-family="sans-serif" font-size="14">',
         '<rect width="680" height="304" fill="white"/>']
for i, phase in enumerate(("A1", "B", "A2")):
    chart.append(f'<rect x="{34+210*i}" y="34" width="210" height="214" fill="{["#eef4fa","#fcf1df"][i%2]}"/>')
    chart.append(f'<text x="{130+210*i}" y="24">{phase}</text>')
for j in range(5):
    y = 248 - j*53.5
    chart.append(f'<path d="M34 {y}h630" stroke="#ccd4db"/><text x="1" y="{y+5}">{j/4:g}</text>')
for i, (key, label, color) in enumerate([("familiarity","Знакомость","#166591"),("confidence","Уверенность","#00865a"),
                                         ("surprise","Ошибка","#c3431d"),("eta","Пластичность","#8243b7")]):
    points = " ".join(f"{44+21*j},{248-214*r[key]}" for j,r in enumerate(report["stages"]) if r[key] is not None)
    chart.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6"/>')
    chart.append(f'<text x="{40+160*i}" y="282" fill="{color}">{label}</text>')
display(SVG("".join(chart)+"</svg>"))
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Свободный опыт
Создайте пустое ядро ячейкой ниже. Для другого собеседника укажите sid="B".
F — знакомость, C — уверенность до наблюдения, S — ошибка, η — скорость обучения.
Прочерк означает отсутствие замера. Для sequence показано ожидание предыдущего входа.
Знакомость текущего входа отдельно указана в строке энергии.
Для сохранения используйте chat_core.save("state43.json").
""")
    cells[4] = cell("code", '''
from dataclasses import asdict
chat_core = fresh()

def ask(text, sid="A"):
    turn = chat_core.hear(text, sid)
    print("Энергия", num(chat_core.energy), "F входа", num(turn.input_familiarity))
    show(dict(prompt=text, **asdict(turn)))

def rest():
    for _ in range(6):
        chat_core.tick_idle()
''')
    cells[5] = cell("code", '# ask("Тебя зовут Мара.")')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v43.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

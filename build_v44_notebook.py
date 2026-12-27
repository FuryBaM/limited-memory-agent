"""Build a CPU-only Kaggle notebook without weights or outputs."""
import json
from build_v43_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V44 · Связи между словами
Включите Internet и разрешите чтение GITHUB_TOKEN для загрузки приватного кода.
Run All работает на CPU. Веса скачивать не нужно.
Каждый пример начинается с пустой памяти. Для диалога создаётся отдельное ядро.
""")
    code = "".join(cells[1]["source"]).replace("diagnose_v43", "diagnose_v44")
    code = code.replace('"diagnose_v42", "diagnose_v44"', '"diagnose_v42", "diagnose_v43", "diagnose_v44"')
    cells[1] = cell("code", code)
    cells[2] = cell("code", '''
from IPython.display import FileLink, display

report = evaluate()
out = work / "mara_v44.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
for version in ("v43", "v44"):
    data = report[version]
    print(version, "две позиции", data["randomized"], "три позиции", data["permutations"])
    for case, row in data["cases"].items():
        print("✓" if row["passed"] else "×", case, repr(row["actual"]), row["source"])
for prefix, turns in report["corrections"].items():
    print(prefix or "Без префикса", [(r["answer"], round(r["confidence"], 3)) for r in turns])
for text, metrics in report["prediction"].items():
    print(text, metrics)
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Диалог
Повторное выполнение следующей ячейки очистит память диалога.
Используйте ask("фраза") или ask("фраза", sid="B"). Для сохранения вызовите chat_core.save("state44.json").
Показатели sequence относятся к прогнозу предыдущего хода. Источник links означает прогноз из связей слов.
""")
    cells[4] = cell("code", '''
chat_core = fresh()

def ask(text, sid="A"):
    turn = chat_core.hear(text, sid)
    print("Мара", turn.text or "…", turn.source, "F входа", round(turn.input_familiarity, 3))
    for measurement in turn.measurements:
        print(measurement)
    return turn.text

def rest():
    for _ in range(6):
        chat_core.tick_idle()
''')
    cells[5] = cell("code", '''
for line in ("красный круг", "алый шар", "синий круг", "лазурный шар",
             "красный квадрат", "алый куб", "синий квадрат"):
    print("Вход", line)
    ask(line)
''')
    cells.append(cell("code", 'chat_core = fresh()  # Чистая память для своего диалога'))
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v44.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

"""Lightweight CPU diagnostics and a separate blank dialogue."""
import json
from build_v44_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V45 · Память событий
Включите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU без скачивания весов.
Мара прогнозирует следующую внешнюю реплику. Русский разбор ролей, вопросов и давления отключён.
Сравниваем две версии с одинаковыми входами. NoHistory сохраняет переходы между репликами,
Core45 дополнительно использует след трёх предыдущих ходов. После двух учебных раундов
считаем прогнозы до предъявления ответа. Каждый язык проверяется на четырёх сидах.
""")
    code = "".join(cells[1]["source"]).replace("diagnose_v44", "diagnose_v45")
    code = code.replace('"diagnose_v45.py", "diagnose_v42.py"', '"diagnose_v45.py", "diagnose_v44.py", "diagnose_v42.py"')
    code = code.replace('"diagnose_v43", "diagnose_v45"', '"diagnose_v43", "diagnose_v44", "diagnose_v45"')
    cells[1] = cell("code", code)
    cells[2] = cell("code", '''
from IPython.display import FileLink, display
report = evaluate()
out = work / "mara_v45.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
for language, gaps in report["context"].items():
    print(language, " | промежуточных реплик | без следа | со следом")
    for gap, trials in gaps.items():
        print(gap, *[f"{r['correct']}/{r['total']}" for r in trials.values()])
data = report["transfer"]
print(data["randomized"], data["permutations"])
for name, row in data["cases"].items():
    print("✓" if row["passed"] else "×", name, repr(row["actual"]), row["source"])
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Свой эксперимент
ask() показывает прогноз следующего входа. current относится к текущей подсказке, previous — к закрытому прогнозу предыдущего хода.
rest() разделяет эпизоды, сохраняя долговременный опыт. Вызов chat_core.save("state45.json") сохраняет состояние.
""")
    cells[5] = cell("code", '''
for _ in range(3):
    for scene, sound in [("дом", "лай"), ("лес", "шум")]:
        rest()
        chat_core.hear(scene)
        print(scene, "→ звук →", chat_core.hear("звук").text or "…")
        chat_core.hear(sound)
''')
    cells[6] = cell("code", 'chat_core = fresh()  # Пустая память для свободного опыта\n# ask("Привет")')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v45.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n",
                                             encoding="utf-8")

"""CPU-only notebook. Run the same utterances with two independent cores."""
import json
from build_v41_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V42 · Прогноз продолжения по опыту
Включите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU без весов.
Ядро получает только реплики. Сравниваются V41 и V42 на одних и тех же входах.
Отчёт не содержит свободный диалог.
""")
    cells[1] = cell("code", "".join(cells[1]["source"]).replace("diagnose_v41", "diagnose_v42"))
    cells[2] = cell("code", '''
report = evaluate()
out = work / "mara_v42.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
for key in ("v41", "v42"):
    result = report[key]
    print(key, result["correct"], "/", len(result["trials"]), "повторы", result["repeats"])
    print("Случайные слова", result["randomized"])
    for trial in result["trials"]:
        last = trial["turns"][-1]
        print(trial["name"], trial["passed"], last["prompt"], "→", repr(last["text"]), last.get("source", ""))
print("Ошибка прогноза при повторении и смене продолжения")
for row in report["v42"]["forecast"]:
    print(row["prompt"], row["surprise"])
from IPython.display import FileLink, display
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Свободный диалог
Выполните ячейку ниже для создания пустой памяти. Дальше вводите ask("...").
Пустая строка означает молчание. Ошибка относится к предыдущему прогнозу следующей
реплики собеседника. None означает отсутствие замера. Для второго человека
используйте sid="B". rest() даёт шесть тактов отдыха. Для сохранения состояния
используйте chat_core.save("mara42.json").
""")
    cells[4] = cell("code", '''
chat_core = fresh()

def ask(text, sid="A"):
    turn = chat_core.hear(text, sid)
    print(f"[ядро] e={chat_core.energy:.3f} вес={turn.weight:.3f} активация={turn.activation:.3f}",
          "ошибка", None if turn.surprise is None else round(turn.surprise, 3))
    print("Мара", turn.source, repr(turn.text))

def rest():
    for _ in range(6):
        chat_core.tick_idle()
''')
    cells[5] = cell("code", '# ask("Тук-тук")')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v42.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

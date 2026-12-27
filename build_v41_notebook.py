"""Lightweight CPU notebook. The interactive session starts empty."""
from build_v34_1_notebook import build, cell, ROOT
import json


def notebook():
    doc = build()
    boot = "".join(doc["cells"][2]["source"]).split("from diagnose_v34_1 import")[0]
    boot = boot.replace("diagnose_v34_1", "diagnose_v41")
    boot = boot[:boot.index('"diagnose_v41.py", "kaggle_train')] + '"diagnose_v41.py"' + boot[boot.index('],\n                       cwd=folder'):]
    doc["cells"] = [
        cell("markdown", """
# Мара V41 · Выбор реплики из опыта
Включите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU без моделей.
Стенд сравнивает одинаковые истории с разными последствиями. В контрольных парах
на время учёта исхода заморожены пластичные веса выбора. В конце отдельная чистая сессия.
"""),
        cell("code", boot + "\nfrom diagnose_v41 import evaluate, fresh"),
        cell("code", '''
report = evaluate()
out = work / "mara_v41.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(report["scores"])
for exp in report["experiments"]:
    print(exp["cue"], exp["heard"])
    for row in exp["cases"]:
        print("заморозка", row["frozen"], "Δ", round(row["delta"], 3),
              row["before"]["text"], "→", row["after"]["text"])
for row in report["session"]:
    print(row["prompt"], "→", repr(row["text"]))
from IPython.display import FileLink, display
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
'''),
        cell("markdown", """
## Живой диалог
Ячейка ниже создаёт пустую память. Дальше вводите ask("...") в новых ячейках.
Пустая строка означает молчание. Для отдельного собеседника используйте sid="B".
Можно оставить только естественный ход беседы. Для явного исхода последней
озвученной реплики доступна outcome(benefit, harm), оба числа от 0 до 1.
rest() даёт шесть тактов паузы. chat_core.save("state.json") сохраняет состояние.
Свободный диалог не входит в отчёт.
"""),
        cell("code", '''
chat_core = fresh()

def ask(text, sid="A"):
    turn = chat_core.hear(text, sid)
    print("[ядро] e=%.3f активация=%.3f вес=%.3f" %
          (chat_core.energy, turn.activation, turn.weight))
    print("Мара", repr(turn.text))

def outcome(benefit, harm, sid="A"):
    token = chat_core.action_token(sid)
    if not token:
        print("Нет открытого действия")
        return
    result = chat_core.outcome(sid, token, benefit, harm)
    print("Δ", result.prev_delta)

def rest():
    for _ in range(6):
        chat_core.tick_idle()
'''),
        cell("code", '# ask("Как тебя зовут?")'),
    ]
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v41.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

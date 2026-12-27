"""Lightweight launcher, shared GitHub bootstrap and optional training from V37."""
import json
from build_v34_1_notebook import ROOT, cell
from build_v37_notebook import notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    for i in (1, 2, 5, 9):
        code = "".join(cells[i]["source"]).replace("37", "38")
        if i == 2:
            code = code.replace('"diagnose_v38.py",', '"diagnose_v38.py", "diagnose_v37.py",')
        if i == 9:
            code = code.replace("d, plan, speech =", "d, plan, speech, error =")
            code = code.replace('    print("Мара",', '''    if error is not None:
        frame = chat_core.memory.working.get(sid)
        print("Ошибка прогноза", round(error, 3), "открыт вопрос", bool(frame and frame.role))
    print("Мара",''')
        cells[i] = cell("code", code)
    cells[0] = cell("markdown", """
# Мара V38 · Непрерывность мысли
Включите Internet и доступ к GITHUB_TOKEN. Через Add Input подключите mara_voice и
mara_voice_bridge, включите GPU и нажмите Run All. Обучается только адаптер V38.
Старые адаптеры V36 и V37 несовместимы. Без моделей работает локальная проверка на CPU.
""")
    cells[6] = cell("markdown", """
## Сравнение одинаковых диалогов
В working доступны текущий предмет и незакрытый вопрос. В disabled они отключены.
before_repair считает только правильные финальные ответы модели до страховочной замены.
correct включает замены и локальную реализацию. Для анализа скачайте mara_v38.json.
""")
    cells[7] = cell("code", '''
for mode in ("core", "voice"):
    if mode not in report:
        continue
    block = report[mode]
    for variant in ("working", "disabled"):
        print(mode, variant, block[variant]["scores"])
    for trial in block["working"]["trials"]:
        print(trial["name"], trial["correct"])
        for t in trial["turns"]:
            print(t["prompt"], "→", t["role"], t["source"], t["text"])
    print("Гейт", sum(r["passed"] for r in block["gate"]), "/", len(block["gate"]))
from IPython.display import FileLink, display
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[-1] = cell("code", '''
ask("У меня есть собака.")
ask("Барсик.")
ask("Он любит плавать.")
ask("Что любит моя собака?")
''')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v38.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

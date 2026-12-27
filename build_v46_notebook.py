"""Small Kaggle CPU launcher for V46."""
import json
from build_v45_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V46 · Затухание следов
Разрешите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU, без весов.
После двух учебных раундов на каждом из четырёх сидов сравниваем V45 и V46.
Вставляем от 0 до 20 одинаковых реплик. Отдельно измеряем след после 1 и 6 предъявлений
на фоне 64 разных входов. В обоих опытах обучение продолжается во время проверки.
""")
    code = "".join(cells[1]["source"]).replace("diagnose_v45", "diagnose_v46")
    code = code.replace('"diagnose_v46.py", "diagnose_v44.py"', '"diagnose_v46.py", "diagnose_v45.py", "diagnose_v44.py"')
    code = code.replace('"diagnose_v44", "diagnose_v46"', '"diagnose_v44", "diagnose_v45", "diagnose_v46"')
    cells[1] = cell("code", code)
    report = "".join(cells[2]["source"]).replace("mara_v45", "mara_v46").replace("без следа | со следом", "V45 | V46")
    cells[2] = cell("code", report + """
for n, test in report["pressure"].items():
    print("Повторов", n, " | ход | активация | занято слотов")
    for r in test["samples"]:
        a = r["activation"]
        print(r["turn"], round(a, 4) if a is not None else "вытеснен", r["slots"])
""")
    cells[3] = cell("markdown", """
## Свой опыт
ask() выводит прогноз. rest() даёт шесть тактов тишины. Следы постепенно угасают.
Для сохранения вызовите chat_core.save("state46.json"). trace("дом") показывает активацию следа реплики.
""")
    cells[4] = cell("code", "".join(cells[4]["source"]) + """
from diagnose_v46 import event
def trace(text, sid="A"):
    row = event(chat_core, text, sid)
    return None if row is None else row.activation
""")
    cells[5] = cell("code", '''
for _ in range(3):
    for scene, sound in [("дом", "лай"), ("лес", "шум")]:
        rest()
        chat_core.hear(scene)
        for _ in range(6):
            chat_core.hear("пауза")
        print(scene, "след", trace(scene), "→ звук →", chat_core.hear("звук").text or "…")
        chat_core.hear(sound)
''')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v46.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n",
                                             encoding="utf-8")

"""Small launcher, compatible with an existing V38 voice adapter."""
import json
from build_v38_notebook import ROOT, cell, notebook as previous
from diagnose_v39 import DOG, PAIR


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V39 · Внимание и обучение в диалоге
Включите Internet и GITHUB_TOKEN. Run All работает на CPU без весов.
Для проверки речи подключите mara_voice и mara_voice_bridge, включите GPU.
В ADAPTER можно указать путь к mara_v38.safetensors. Если веса речи подключены,
а адаптера нет, обучится только речевой адаптер. Ядро учится во время беседы.
""")
    for i in (2, 5, 6, 9):
        code = "".join(cells[i]["source"]).replace("v38", "v39").replace("V38", "V39")
        code = code.replace("dialogue38", "dialogue39").replace("chat38", "chat39")
        code = code.replace('"diagnose_v39.py",', '"diagnose_v39.py", "diagnose_v38.py",') if i == 2 else code
        code = code.replace("открыт вопрос", "ожидается уточнение")
        cells[i] = cell(cells[i]["cell_type"], code)
    cells[-1] = cell("code", "\n".join(f'ask("{text}")' for text in DOG + PAIR))
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v39.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

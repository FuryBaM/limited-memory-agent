"""Portable CPU-first launcher, no model training."""
import json
from build_v39_notebook import ROOT, cell, notebook as previous
from diagnose_v40 import LESSON


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V40 · Обучение из разговора
Включите Internet и доступ к GITHUB_TOKEN. Run All запускает проверку на CPU без обучения.
Для необязательной нейронной речи подключите голос, мост и готовый адаптер V38/V39.
Укажите путь к адаптеру ниже. Ответы memory_copy копируются напрямую из памяти.
""")
    cells[1] = cell("code", '''
VOICE_DIR = ""
BRIDGE_DIR = ""
ADAPTER = ""  # оставьте пустым для работы без весов
''')
    bootstrap = "".join(cells[2]["source"]).replace("diagnose_v39", "diagnose_v40").replace("V39", "V40")
    cells[2] = cell("code", bootstrap)
    cells[3] = cell("code", '''
out = work / "mara_v40.json"
args = [sys.executable, "-u", str(REPO / "diagnose_v40.py"), "--out", str(out)]
if ADAPTER:
    voice = locate(VOICE_DIR, "mara_voice", "mara_voice_config.json")
    bridge_dir = locate(BRIDGE_DIR, "mara_voice_bridge", "thought_bridge.json")
    if not voice or not bridge_dir:
        raise ValueError("Для адаптера подключите голос и мост")
    ADAPTER = str(Path(ADAPTER).resolve())
    args.extend(["--voice", str(voice), "--bridge", str(bridge_dir), "--load-adapter", ADAPTER])
subprocess.run(args, cwd=REPO, check=True)
report = json.loads(out.read_text(encoding="utf-8"))
''')
    cells[4] = cell("markdown", """
В disabled отключена запись новых смысловых связей. Сравните recalled и abstained.
Последние ячейки запускают отдельное пустое ядро. Чтобы учить его своим словам,
повторите ячейку с определением ask и введите собственные реплики вместо примера.
""")
    code = "".join(cells[9]["source"]).replace("dialogue39", "dialogue40").replace("chat39", "chat40")
    code = code.replace('    if error is not None:', '''    if speech.source == "memory_copy":
        print("Уверенность", round(plan.confidence, 3))
    if error is not None:''')
    doc["cells"] = cells[:5] + [cells[7], cells[8], cell("code", code),
                                cell("code", "\n".join(f'ask("{text}")' for text in LESSON))]
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v40.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

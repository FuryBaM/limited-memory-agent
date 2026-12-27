"""Reuse Kaggle setup and optional base model preparation from V35."""
import json
from build_v34_1_notebook import ROOT, build, cell


def notebook():
    doc = build(v35=True)
    old = doc["cells"]
    setup = "".join(old[2]["source"]).replace("V35", "V37")
    setup = setup.replace('folder / "diagnose_v35.py"', 'folder / "diagnose_v37.py"')
    setup = setup.replace('"diagnose_v35.py",', '"diagnose_v37.py", "diagnose_v35.py",')
    doc["cells"] = [
        cell("markdown", """
# Мара V37 · Единый речевой план
Включите Internet и доступ к GITHUB_TOKEN. Через Add Input подключите сохранённые
mara_voice и mara_voice_bridge, включите GPU и нажмите Run All.
Обучается только новый адаптер. Веса V36 для него не подходят.
Без моделей доступна проверка на CPU с локальными фразами.
"""),
        cell("code", "".join(old[1]["source"]) + '''
STEPS = 480
ADAPTER = ""  # для повторного запуска укажите готовый mara_v37.safetensors
'''),
        cell("code", setup), *old[3:5],
        cell("code", """
out = work / "mara_v37.json"
args = ["--out", out, "--steps", STEPS]
if voice and bridge_dir:
    args.extend(["--voice", voice, "--bridge", bridge_dir])
if ADAPTER:
    args.extend(["--load-adapter", ADAPTER])
run("diagnose_v37.py", *args)
report = json.loads(out.read_text(encoding="utf-8"))
"""),
        cell("markdown", """
## Результаты
before_repair учитывает нейронные ответы на фактические вопросы до исправления.
В final также входят замены. local означает работу без модели, repair — отклонённую генерацию.
gate проверяет одинаковое воспоминание при разных принудительно заданных решениях.
conversations показывает решения ядра в обычном диалоге.
"""),
        cell("code", '''
for mode in ("core", "voice"):
    if mode not in report:
        continue
    block = report[mode]
    print(mode, block["speech_scores"], block["sources"])
    for r in block["gate"]:
        print(r["mode"], r["intent"], r["passed"], r["source"], r["text"])
    for group in block["conversations"]:
        for r in group:
            print(r["prompt"], "→", r["role"], r["source"], r["text"])
from IPython.display import FileLink, display
print("Скачайте из Output", out)
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
'''),
        old[-3],
        cell("code", '''
from mara.dialogue35 import fresh35
from mara.dialogue37 import chat37
chat_core = fresh35()
bridge = adapter = None
if "voice" in report:
    from mara.voice37 import Voice37
    bridge = load_bridge(bridge_dir, voice)
    adapter = Voice37(bridge).load(ADAPTER or out.with_suffix(".safetensors"))

def rest():
    for _ in range(6):
        chat_core.tick_idle()
    print("Закреплено связей", chat_core.consolidate_meanings())

def ask(text, sid="Я"):
    d, plan, speech = chat37(chat_core, bridge, adapter, sid, text)
    print(f"[ядро] {d.mode} {d.intent} e={chat_core.energy:.3f} fam={chat_core.familiarity(sid):.3f} "
          f"dw={chat_core.metabolism.last.delta_w:.3f} план={plan.role if plan else None}")
    print("Мара", speech.source, speech.text or "(молчит)")
'''), old[-1]]
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v37.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

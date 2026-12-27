"""Keep the same private GitHub bootstrap and optional V33 training cells as V35."""
import json
from build_v34_1_notebook import ROOT, build, cell


def notebook():
    base = build(v35=True)
    old = base["cells"]
    setup = "".join(old[2]["source"]).replace("V35", "V36")
    setup = setup.replace('folder / "diagnose_v35.py"', 'folder / "diagnose_v36.py"')
    setup = setup.replace('"diagnose_v35.py",', '"diagnose_v36.py", "diagnose_v35.py",')
    chat = "".join(old[-2]["source"]).replace("import chat, fresh35", "import fresh35")
    chat = chat.replace("chat_core = fresh35()", """from mara.articulation import chat36
adapter = None
if bridge:
    from mara.voice36 import Voice36
    adapter = Voice36(bridge).load(ADAPTER or out.with_suffix(".safetensors"))
chat_core = fresh35()""")
    chat = chat.replace("d, recall, reply = chat(chat_core, bridge, sid",
                        "d, recall, speech = chat36(chat_core, bridge, adapter, sid")
    chat = chat.replace('    if bridge:\n        print("Мара", reply or "(молчит)")',
                        '    print("Мара", speech.source, speech.text or "(молчит)")')
    base["cells"] = [
        cell("markdown", """
# Мара V36 · Проверка речи
Включите Internet и доступ к GITHUB_TOKEN. Подключите Output с mara_voice и mara_voice_bridge
через Add Input, включите GPU и нажмите Run All. По умолчанию обучается только новый адаптер.
Без весов доступна проверка прямого копирования на CPU. Для создания отсутствующих весов
включите TRAIN_MISSING. Это длительное обучение V33.
"""),
        cell("code", "".join(old[1]["source"]) + '''
STEPS = 160
ADAPTER = ""  # путь к готовому mara_v36.safetensors для повторного запуска
'''),
        cell("code", setup), *old[3:5],
        cell("code", """
out = work / "mara_v36.json"
args = ["--out", out, "--steps", STEPS]
if voice and bridge_dir:
    args.extend(["--voice", voice, "--bridge", bridge_dir])
if ADAPTER:
    args.extend(["--load-adapter", ADAPTER])
run("diagnose_v36.py", *args)
report = json.loads(out.read_text(encoding="utf-8"))
"""),
        cell("markdown", """
## Как читать результаты
eligible — число разрешённых reply с ожидаемым фактом. before_repair — принятые ответы до
страховочного исправления, включая обученное копирование. pointer_disabled — та же модель
с заблокированными командами копирования. final учитывает и прямые исправления.
copy_only означает работу без речевой модели. В контрольных вопросах ожидается отсутствие факта.
"""),
        cell("code", """
for mode in ("core", "voice"):
    if mode not in report:
        continue
    block = report[mode]
    print(mode, block["speech_scores"], block["sources"])
    for w in block["worlds"][:2]:
        for r in w["stages"]["direct"]:
            print(r["question"], r["answer"], r["intent"])
            print("V35", repr(r.get("with_recall")), "Без копирования", repr(r.get("without_pointer")))
            print("V36", r["articulation"])
from IPython.display import FileLink, display
print("Скачайте из Output", out)
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
"""),
        old[-3], cell("code", chat), old[-1]]
    return base


if __name__ == "__main__":
    (ROOT / "kaggle_v36.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

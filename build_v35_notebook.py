"""Reuse the V34.1 Kaggle setup and optional checkpoint preparation."""
import json
from build_v34_1_notebook import ROOT, build, cell


def adapt(cells):
    settings = "".join(cells[1]["source"]).replace("TRAIN_MISSING = True", "TRAIN_MISSING = False")
    setup = "".join(cells[2]["source"]).replace("V34.1", "V35")
    setup = setup.replace('folder / "diagnose_v34_1.py"', 'folder / "diagnose_v35.py"')
    setup = setup.replace('"diagnose_v34_1.py",', '"diagnose_v35.py", "diagnose_v34_1.py",')
    return [
        cell("markdown", """
# Мара V35 · Что вспоминает ядро?
Включите Internet и разрешите чтение GitHub через **GITHUB_TOKEN**.
Нажмите **Run All**. Без моделей выполняется проверка ядра на CPU.
Для проверки речи подключите Output с **mara_voice** и **mara_voice_bridge** через Add Input.
Обучение выключено. Включайте TRAIN_MISSING только для создания отсутствующих весов на GPU.
"""),
        cell("code", "\n".join(line for line in settings.splitlines() if "RUN_SLEEP" not in line)),
        cell("code", setup),
        *cells[3:5],
        cell("code", """
out = work / "mara_v35.json"
args = ["--out", out]
if voice and bridge_dir:
    args.extend(["--voice", voice, "--bridge", bridge_dir])
run("diagnose_v35.py", *args)
report = json.loads(out.read_text(encoding="utf-8"))
"""),
        cell("markdown", """
## Внутренние ответы до речи
В before и no_memory успех означает воздержание. Остальные строки требуют правильное имя и город.
В режиме voice работает Вернике, отдельно показаны ответы декодера без подсказки и с воспоминанием.
Подсказка передаётся только при разрешённом reply. Сопоставьте тексты вручную.
"""),
        cell("code", """
for key in ("core", "voice"):
    if key not in report:
        continue
    block = report[key]
    print(key, "                имя  город")
    for stage, s in block["scores"].items():
        print(f'{stage:18} {s["direct"]}/6   {s["two_hop"]}/6')
    for world in block["worlds"][:2]:
        print(world["turns"][1]["text"])
        for stage in ("direct", "restart", "corrected"):
            for r in world["stages"][stage]:
                print(stage, r["answer"], round(r["confidence"], 3), r["intent"],
                      repr(r.get("raw")), repr(r.get("with_recall")))
from IPython.display import FileLink, display
print("Скачайте из Output", out)
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
"""),
        cell("markdown", "## Свой диалог · Запускайте ask и rest() в следующих ячейках. Здесь отдельное ядро."),
        cell("code", '''
from mara.dialogue35 import chat, fresh35
bridge = load_bridge(bridge_dir, voice) if "voice" in report else None
chat_core = fresh35()
histories = {}

def rest():
    for _ in range(6):
        chat_core.tick_idle()
    print("Закреплено связей", chat_core.consolidate_meanings())

def ask(text, sid="Я"):
    d, recall, reply = chat(chat_core, bridge, sid, text, histories.setdefault(sid, []))
    print(f"[ядро] {d.mode} {d.intent} e={chat_core.energy:.3f} fam={chat_core.familiarity(sid):.3f} "
          f"dw={chat_core.metabolism.last.delta_w:.3f} surprise={recall.surprise:.3f}")
    print("Воспоминание", recall.answer, "оценка", round(recall.confidence, 3), recall.steps)
    if bridge:
        print("Мара", reply or "(молчит)")
'''),
        cell("code", '''
ask("Рита живёт в Томске.")
ask("Зелёный блокнот хранит Рита.")
ask("В каком городе живёт хранитель зелёного блокнота?")
''')]


if __name__ == "__main__":
    (ROOT / "kaggle_v35.ipynb").write_text(
        json.dumps(build(v35=True), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

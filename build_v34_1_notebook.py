"""Generate the lightweight Kaggle launcher. Source and weights stay outside the notebook."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(True))
    if kind == "code":
        result.update(outputs=[], execution_count=None)
    return result


def build(v35=False):
    cells = [
        cell("markdown", """
# Мара V34.1 · От обучения до проверки памяти
Включите GPU, Internet и доступ к Kaggle Secret **GITHUB_TOKEN** с чтением репозитория.
Нажмите **Run All**. Готовые модели из working или Add Input используются на месте.
Если весов нет, по умолчанию запускается длительное обучение по рецепту V33.
В конце скачайте только **mara_v34_1.json**. Для диалога доступна функция **ask**.
"""),
        cell("code", '''
VOICE_DIR = ""    # пусто = автопоиск
BRIDGE_DIR = ""
TRAIN_MISSING = True  # False для диагностики без обучения недостающих моделей
RUN_SLEEP = True      # отдельный опыт V33 с временным обновлением моста
RESUME_VOICE = False  # True для продолжения прерванных 3000 шагов в working
'''),
        cell("code", '''
import json, os, subprocess, sys, tempfile
from pathlib import Path

work = Path("/kaggle/working")
if not work.is_dir():
    work = Path.cwd()

def get_code():
    for folder in (Path("/kaggle/input/limited-memory-agent"), work / "mara"):
        if (folder / "diagnose_v34_1.py").is_file():
            return folder
    # Git получает секрет только в окружении дочернего процесса.
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("GITHUB_TOKEN").strip()
    folder = Path(tempfile.mkdtemp(prefix="mara341-"))
    with tempfile.TemporaryDirectory() as td:
        helper = Path(td) / "askpass"
        helper.write_text('#!/bin/sh\\nprintf "%s\\\\n" "$MARA_GIT_TOKEN"\\n')
        helper.chmod(0o700)
        env = dict(os.environ, GIT_ASKPASS=str(helper), MARA_GIT_TOKEN=token,
                   GIT_TERMINAL_PROMPT="0")
        git = ["git", "-c", "credential.helper=", "-c", "credential.username=x-access-token"]
        subprocess.run(git + ["clone", "--depth=1", "--branch=main", "--filter=blob:none",
                       "--no-checkout", "https://github.com/FuryBaM/limited-memory-agent.git",
                       str(folder)], env=env, check=True)
        subprocess.run(git + ["checkout", "HEAD", "--", "mara", "dual_v9.py",
                       "diagnose_v34_1.py", "kaggle_train_mara_voice.py",
                       "kaggle_train_thought_bridge.py", "v25/crime_and_punishment.txt"],
                       cwd=folder, env=env, check=True)
    return folder

REPO = get_code()
sys.path.insert(0, str(REPO))
for name in list(sys.modules):
    if name in ("diagnose_v34_1", "mara") or name.startswith("mara."):
        del sys.modules[name]
from diagnose_v34_1 import locate, load_bridge, fresh
print("Код V34.1", REPO)
'''),
        cell("code", '''
from importlib.util import find_spec

def require(package):
    if find_spec(package) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

def run(script, *args):
    subprocess.run([sys.executable, "-u", str(REPO / script), *map(str, args)],
                   cwd=REPO, check=True)

voice = locate(VOICE_DIR, "mara_voice", "mara_voice_config.json")
bridge_dir = locate(BRIDGE_DIR, "mara_voice_bridge", "thought_bridge.json")
if bridge_dir and not voice:
    raise ValueError("Укажите VOICE_DIR для уже обученного моста.")
if RESUME_VOICE and (not TRAIN_MISSING or bridge_dir or voice != work / "mara_voice"):
    raise ValueError("Продолжать можно только голос из working до обучения моста.")
if TRAIN_MISSING or (voice and bridge_dir):
    require("safetensors")
if TRAIN_MISSING and (not voice or RESUME_VOICE):
    require("datasets")
    voice = work / "mara_voice"
    run("kaggle_train_mara_voice.py", "--out-dir", voice,
        "--corpus", "v25/crime_and_punishment.txt", "--hf-sources",
        "Den4ikAI/russian_dialogues::20000", "Imperius/ru-classic::1500",
        "wikimedia/wikipedia:20231101.ru:8000", "--vocab-size", 16384,
        "--seq-len", 512, "--batch-size", 4, "--grad-accum", 8,
        "--max-steps", 3000, "--save-every", 200, "--resume")
print("Голос", voice)
'''),
        cell("code", '''
if TRAIN_MISSING and not bridge_dir:
    bridge_dir = work / "mara_voice_bridge"
    run("kaggle_train_thought_bridge.py", "--mode", "drive", "--model", voice,
        "--out-dir", bridge_dir, "--lora-r", 0, "--steer-layers", 4,
        "--epochs", 10, "--pref-epochs", 4, "--perception-epochs", 25,
        "--batch-size", 4, "--grad-accum", 2, "--lr", "6e-4")
print("Мост", bridge_dir)
'''),
        cell("code", '''
out = work / "mara_v34_1.json"
args = ["--out", out]
if voice and bridge_dir:
    args.extend(["--voice", voice, "--bridge", bridge_dir])
if RUN_SLEEP:
    args.append("--sleep")
run("diagnose_v34_1.py", *args)
report = json.loads(out.read_text(encoding="utf-8"))
print(report["status"], out)
'''),
        cell("markdown", """
### Привыкание
Среднее по последним четырём репликам из 12. Сначала контролируемый сигнал с фиксированной теплотой,
затем живое восприятие Вернике на тех же фразах. Для каждой строки создаётся новое ядро.
"""),
        cell("code", '''
from statistics import mean
for source in ("synthetic", "wernicke"):
    if source not in report:
        continue
    print(source, "                               fam      |ΔW|      |W|   энергия")
    for person in (False, True):
        for topic in (False, True):
            rows = [r for r in report[source] if r["new_person"] == person and r["new_topic"] == topic][-4:]
            print("разные люди" if person else "один человек", "разные темы" if topic else "одна тема  ",
                  *(f"{mean(r[k] for r in rows):9.4f}" for k in ("fam","dw","weight_norm","energy")))
'''),
        cell("markdown", """
### Влияет ли ядро на речь?
Один вопрос, одинаковое жадное декодирование. Сравниваем голос отдельно, полный мост,
перемешанные данные и нулевой префикс без steering. TV от 0 до 1 показывает, насколько
изменилось распределение первого токена относительно полного моста. Это мера влияния, не качества.
"""),
        cell("code", '''
for r in report.get("ablation", []):
    print(r["prompt"], r["mode"], r["intent"])
    if r["allow"]:
        for key in ("voice", "real", "shuffled", "zero"):
            print(f"  {key:10}", repr(r[key]))
        print("  TV shuffle / zero", round(r["tv_shuffled"],5), round(r["tv_zero"],5))
'''),
        cell("markdown", """
### Два мира, одинаковые вопросы
Лада живёт в Омске, Вера в Туле. Хранитель ключа различается и потом меняется.
Только **prompt_only** даёт факты прямо в тексте вопроса через историю чата.
**muted_assoc** обнуляет полезную нагрузку ассоциативных токенов после перезапуска.
Сравнивайте **sleep_branch** с **idle**. В колонке target отмечено лишь упоминание ожидаемого
варианта без второго имени или города. Проверьте смысл ответов вручную, включая отрицания.
"""),
        cell("code", '''
worlds = report.get("worlds", [])
for i, w in enumerate(worlds):
    print("Мир", i+1, "Сон", w["sleep"])
    for stage, rows in w["stages"].items():
        for r in rows:
            print(f'{stage:14} {r["expected"]:5} {r["mention"]:8}', repr(r["reply"]) if r["allow"] else r["mode"])
if len(worlds) == 2:
    print("Ожидаемый вариант упомянут в обоих мирах (из 2 вопросов)")
    for stage, distances in report["between_worlds"].items():
        pairs = zip(*(w["stages"][stage] for w in worlds))
        print(stage, sum(all(r["mention"]=="target" for r in pair) for pair in pairs),
              "L2 входа", [round(r["brain_l2"], 5) for r in distances],
              "TV", [round(r["first_token_tv"], 6) if r["first_token_tv"] is not None else None for r in distances])
'''),
        cell("code", '''
from IPython.display import FileLink, display
if report["status"] != "complete":
    print("Прогон неполный. Проверьте пути к обеим моделям.")
print("Для разбора V35 скачайте файл из Output", out)
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
'''),
        cell("markdown", "### Диалог после диагностики · В новой ячейке вызовите `ask('Привет!')`."),
        cell("code", '''
if report["status"] == "complete":
    bridge = load_bridge(bridge_dir, voice)
    chat_core = fresh()
    histories = {}

    def ask(msg, sid="Я"):
        history = histories.setdefault(sid, [])
        d, reply = bridge.respond_turn(chat_core, sid, msg, history=history)
        if reply:
            history.append((msg, reply))
            del history[:-2]
        print(f"Мара [{d.mode} trust={d.trust_level:.2f} e={chat_core.energy:.2f} "
              f"fam={chat_core.familiarity(sid):.3f} dw={chat_core.metabolism.last.delta_w:.4f}]",
              reply or "(молчит)")
        return reply

    _ = ask("Привет! Давай спокойно поговорим.")
''')]
    if v35:
        from build_v35_notebook import adapt
        cells = adapt(cells)
    return dict(nbformat=4, nbformat_minor=4, cells=cells, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python")))


if __name__ == "__main__":
    (ROOT / "kaggle_diagnostics_v34_1.ipynb").write_text(
        json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

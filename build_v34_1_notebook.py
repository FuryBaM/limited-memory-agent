"""Build a standalone offline Kaggle notebook from the working tree."""
import base64
import json
from pathlib import Path
import textwrap
import zlib

ROOT = Path(__file__).resolve().parent


def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(True))
    if kind == "code":
        result.update(outputs=[], execution_count=None)
    return result


def build():
    files = [ROOT / "dual_v9.py", ROOT / "diagnose_v34_1.py", *sorted((ROOT/"mara").glob("*.py"))]
    sources = {f.relative_to(ROOT).as_posix(): f.read_text(encoding="utf-8") for f in files}
    bundle = base64.b64encode(zlib.compress(json.dumps(sources, ensure_ascii=False).encode(), 9))
    data = "\n".join(textwrap.wrap(bundle.decode(), 110))
    cells = [
        cell("markdown", """
# Мара V34.1 · Чему научил разговор?
В Kaggle подключите сохранённый Output с **mara_voice** и **mara_voice_bridge** через Add Input.
Можно запустить и в сессии после обучения. Нажмите **Run All**. Интернет и токен GitHub не нужны.
Код V34 встроен. Весов в ноутбуке нет. Без весов выполнится только синтетический контроль.

Первые проверки проходят с замороженными весами. Отдельная ветка сна V33 делает до трёх шагов
оптимизации в памяти процесса и восстанавливает исходные веса. Отключите её для полностью
безградиентного прогона. Исходные файлы читаются без изменений.
"""),
        cell("code", '''
# Оставьте пустыми для автопоиска. При нескольких копиях укажите каталоги вручную.
VOICE_DIR = ""
BRIDGE_DIR = ""
RUN_SLEEP = True
'''),
        cell("markdown", "### Автономная копия исходников V34 и диагностики\nЯчейку можно свернуть."),
        cell("code", '''
import base64, json, zlib, sys, subprocess, tempfile
from pathlib import Path
payload = """''' + data + '''"""
sources = json.loads(zlib.decompress(base64.b64decode(payload)))
print("Модулей", len(sources))
'''),
        cell("code", '''
work = Path("/kaggle/working")
if not work.is_dir():
    work = Path.cwd()
out = work / "mara_v34_1.json"
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    for name, content in sources.items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve())
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(content, encoding="utf-8")
    cmd = [sys.executable, "-u", str(root / "diagnose_v34_1.py"), "--out", str(out)]
    if VOICE_DIR:
        cmd.extend(["--voice", str(Path(VOICE_DIR).resolve())])
    if BRIDGE_DIR:
        cmd.extend(["--bridge", str(Path(BRIDGE_DIR).resolve())])
    if RUN_SLEEP:
        cmd.append("--sleep")
    subprocess.run(cmd, check=True, cwd=root)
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
''')]
    return dict(nbformat=4, nbformat_minor=4, cells=cells, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python")))


if __name__ == "__main__":
    (ROOT / "kaggle_diagnostics_v34_1.ipynb").write_text(
        json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

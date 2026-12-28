"""Kaggle CPU notebook: build the shared library before importing the learner."""
import json
from build_v53_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V54 · Битовые плоскости
Run All · CPU · Internet и GITHUB_TOKEN. Ячейка соберёт libmara через C++17.
Восемь словарей, три независимых потока округления. Прогон занимает несколько минут.
У V53 и V54 одинаковые шкалы и входы. После отдыха идёт шесть опровержений
и шесть подтверждений D. Отдельная копия получает 12 подтверждений.
""")
    code = "".join(cells[1]["source"])
    code = code.replace('folder / "diagnose_v53.py"', 'folder / "diagnose_v54.py"')
    code = code.replace('"diagnose_v53.py", "diagnose_v52.py"', '"native", "build_libmara.py", "diagnose_v54.py", "diagnose_v53.py", "diagnose_v52.py"')
    code = code.replace('"diagnose_v53", "dual_v9"', '"diagnose_v53", "diagnose_v54", "dual_v9"')
    code = code.replace("from diagnose_v53 import", """# Input datasets may be read-only. Always use a fresh library path.
import shutil
build = Path(tempfile.mkdtemp(prefix="mara54-"))
for folder in ("native","mara"):
    shutil.copytree(REPO / folder, build / folder, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
for file in ("diagnose_v54.py","diagnose_v53.py","diagnose_v52.py","diagnose_v49.py","dual_v9.py","build_libmara.py"):
    shutil.copy2(REPO / file, build / file)
subprocess.run([sys.executable, str(build / "build_libmara.py")], check=True)
sys.path.insert(0, str(build))
from diagnose_v54 import""")
    cells[1] = cell("code", code)
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v54.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Режим · секунды · байты весов · отличия от парной V53 · отличия от FP32")
for name,s in report["summary"].items():
    print(f'{name:10} {s["seconds"]:5.1f} {s["payload"]:6.0f}  {s["different"]}/{s["answers"]}  {s["fp32_diff"]}/{s["answers"]}')
print("Максимальная разница в ошибке прогноза", max(s["max_error_delta"] for s in report["summary"].values()))
for n, rows in report["benchmark"].items():
    print(n, "весов · байты · готовые данные, мкс · с упаковкой, мкс")
    for name,r in rows.items():
        print(f'{name:10} {r["bytes"]:8} {r["hot_us"]:9.1f} {r["full_us"]:9.1f}')
''')
    cells[3] = cell("markdown", """
## Динамика и скорость
Точка 6 — начало подтверждений D. Графики показывают средние по словарям.
Короткий тест времени измеряет один шаг ±1 с насыщением и скалярное произведение
на целых значениях. В planes_sr обновляется в среднем четверть позиций.
В hybrid примерно 1/8 позиций хранится в FP16. Это отдельная нагрузка.
В диалоге mixed54 хранит три коротких вектора в FP16, матрицы в битовых плоскостях.
""")
    plot = "".join(cells[4]["source"]).split("for metric,title")[0]
    cells[4] = cell("code", plot+'''
for key,title in (("activity","Вес D"),("inhibition","Торможение")):
    for group in (("fp32","packed","planes","mixed54"),("fp32","sr54_101","sr54_202","sr54_303")):
        plot(title, {k:report["summary"][k][key] for k in group})
for name in ("hot_us","full_us"):
    print("Ускорение относительно packed ·", name, "· больше 1 означает быстрее")
    for n, rows in report["benchmark"].items():
        print(n, {k:round(rows["packed"][name]/rows[k][name],2) for k in ("planes","planes_sr","hybrid")})
''')
    for i in (5,6):
        src = "".join(cells[i]["source"]).replace("state53","state54").replace("Core53","Core54").replace("dialogue53","dialogue54")
        src = src.replace('precision="fp4"', 'precision="int4_sr"')
        cells[i] = cell(cells[i]["cell_type"], src)
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v54.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n", encoding="utf-8")

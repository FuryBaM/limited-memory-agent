"""Kaggle CPU diagnostics for paired attention and noise trials."""
import json
from build_v71_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V72 · Внимание, торможение и шум
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v72.json.
40 сидов × 24 режима. Одинаковые наблюдения, меняется порядок работы.
A — переключение задач, H — утомление победителей, S — стохастическое округление INT4.
Шум конкуренции выключен (off), воспроизводим (seeded) или записан с RDSEED и резервом ОС (entropy).
""")
    src = "".join(cells[1]["source"]).replace("mara341-","mara72-")
    src = src.replace('folder / "diagnose_v71.py"', 'folder / "diagnose_v72.py"')
    src = src.replace('"diagnose_v71.py",','"diagnose_v72.py","diagnose_v71.py",')
    src = src.replace('"diagnose_v71",','"diagnose_v72","diagnose_v71",')
    cells[1] = cell("code",src.replace("from diagnose_v71","from diagnose_v72"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v72.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("RDSEED",sum(t["rdseed"] for t in report["tapes"].values()),"/",len(report["seeds"])*report["steps"])
print("Точных повторов",report["checks"],"пик",max(v["peak"] for v in report["groups"].values()))
print("Режим             CPU мс  ожид. макс.  энтр. Джини  lag1 память раздел.")
for label,row in report["groups"].items():
    print(f"{label:17}",*(f"{row['avg'][k]:5.3f}" for k in ("cpu_ms","wait","max_wait","entropy","gini","lag1","retention","after")))
''')
    cells[3] = cell("markdown","""
## Парные разницы
Точка показывает среднее изменение по сидам, линия — ±2 стандартные ошибки.
В каждой паре меняется один механизм. Последние две строки показывают взаимодействия.
Ожидание измеряется в тактах до первого шага. Джини снижается при выравнивании нагрузки.
Память — доля прежних победителей на 48 контрольных входах. Разделение — совпадения внутри класса за вычетом совпадений между классами.
""")
    cells[4] = cell("code",'''
def chart(key,title):
    rows = [v[key] for v in report["effects"].values()]
    labels = ["Внимание","Торможение","Округление","Seeded − тишина","RD/ОС − тишина","RD/ОС − seeded","Внимание × торм.","Торм. × RD/ОС"]
    scale = 142/max(1e-9,max(abs(r["mean"])+2*r["se"] for r in rows))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="570" height="265" viewBox="0 0 570 265"><rect width="570" height="265" fill="white"/>',
         f'<text x="8" y="20">{title}</text><path d="M320 30V255" stroke="#aaa"/>']
    for i,(label,r) in enumerate(zip(labels,rows)):
        y = 45+i*29
        x,d = 320+scale*r["mean"],scale*2*r["se"]
        p.append(f'<text x="8" y="{y+5}">{label}</text><path d="M{x-d} {y}H{x+d}" stroke="#166680" stroke-width="2"/><circle cx="{x}" cy="{y}" r="4" fill="#166680"/><text x="480" y="{y+5}">{r["mean"]:+.4f}</text>')
    display(SVG("".join(p)+"</svg>"))
for k,title in zip(("cpu_ms","wait","max_wait","lag1","entropy","gini","unused","retention","after","energy"),
                   ("CPU за 192 шага, мс","Среднее ожидание","Максимум ожидания в серии","Автокорреляция","Энтропия","Джини","Доля неактивных чанков","Память","Разделение","Расход модельной энергии")):
    chart(k,title)
''')
    cells[6] = cell("code","".join(cells[6]["source"]).replace("71","72").replace('regime="both"','regime="fatigue"'))
    cells[8:] = [cell("markdown","## Повтор с записанным шумом на первом сиде"),
                 cell("code",'''
from diagnose_v72 import trial, stimuli
seed = report["seeds"][0]
tape = bytes.fromhex(report["tapes"][str(seed)]["raw"])
r,w,_ = trial(seed,(1,1,1,"entropy"),tape,stimuli(seed))
assert all(r[k]==v for k,v in report["groups"]["A1H1S1-entropy"]["trials"][0].items() if not k.endswith("_ms"))
print("Первые 24 победителя",w[:24])
''')]
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v72.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

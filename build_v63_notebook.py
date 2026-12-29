"""CPU notebook for V63 consolidation and retention."""
import json
from build_v62_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V63 · Что остаётся после сна
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All.
Скачай mara_v63.json после прогона. 40 сидов, 1 / 3 / 12 показов каждой пары,
12 000 тактов покоя (20 минут модельного времени). Во всех ветках одинаковые
начальные веса и состояние ГСЧ. V62 использует прежнее забывание, awake
отключает перенос подтверждений во сне, sleep получает глубину сна от ритма ядра.
""")
    src = "".join(cells[1]["source"]).replace("mara62-","mara63-")
    src = src.replace('folder / "diagnose_v62.py"', 'folder / "diagnose_v63.py"')
    src = src.replace('"diagnose_v62.py",','"diagnose_v63.py","diagnose_v62.py",')
    src = src.replace('"diagnose_v62",','"diagnose_v63","diagnose_v62",')
    cells[1] = cell("code",src.replace("from diagnose_v62","from diagnose_v63"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v63.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Тактов/с",report["timing"]["ticks_s"])
print("Показы · режим · выжило A → B · средний вес · отклик C")
for n,arms in report["retention"].items():
    for mode,data in arms.items():
        p=data["avg"][-1]
        print(f'{n:>3} {mode:6} {100*p["alive"]:6.1f}% {p["weight"]:7.3f} {p["chain"]:8.4f}')
print("Слова · режим · один шаг · два шага · два с перестановкой")
for k,v in report["language"].items():
    a=v["avg"]
    print(f'{k:7} {100*a["direct"]["on"]:5.1f}% {100*a["chain"]["on"]:5.1f}% {100*a["chain"]["shuffled"]:5.1f}%')
''')
    cells[3] = cell("markdown","""
## Как читать графики
Сначала подаём заданные номера победителей, чтобы отдельно проверить механику.
В опыте со словами победителей выбирает банк. Там показан парный балл, половина
балла за ничью. При полном забывании все отклики равны и получается 50%.
Смена продолжения проверяет, мешает ли устойчивость переучиться после сна.
""")
    cells[4] = cell("code",'''
def plot(title,x,series,top):
    print(title)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 183">']
    for k in (0,.5,1):
        y=134-120*k
        parts.append(f'<path d="M33 {y}H402" stroke="#aaa" opacity=".5"/><text x="3" y="{y+4}" font-size="11">{k*top:g}</text>')
    for i,(l,v) in enumerate(series.items()):
        color=("#17659b","#cc5522","#008565")[i]
        pts=" ".join(f"{33+369*t/x[-1]},{134-120*y/top}" for t,y in zip(x,v))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        parts.append(f'<text x="{32+122*i}" y="176" font-size="12" fill="{color}">{l}</text>')
    for j in range(5):
        parts.append(f'<text x="{33+369*j/4}" y="150" font-size="11" text-anchor="middle">{x[-1]*j/4:g}</text>')
    display(SVG("".join(parts)+"</svg>"))
for reps,arms in report["retention"].items():
    plot("Выживание A → B, % · показов "+reps+" · секунды",[t/10 for t in report["ticks"]],
         {m:[100*p["alive"] for p in a["avg"]] for m,a in arms.items()},100)
plot("После 12 показов · секунды",[t/10 for t in report["ticks"]],
     {k:[p[k] for p in report["retention"]["12"]["sleep"]["avg"]] for k in ("stable","pending","chain")},1)
plot("После сна · 10 показов C, затем 10 показов B",list(range(21)),
     {k:[p[k] for p in report["reversal"]["avg"]] for k in ("old","new")},7)
''')
    for i in range(5,10):
        src = "".join(cells[i]["source"]).replace("62","63")
        if i==5:
            src+='\nstrengths() показывает источник, цель, вес, устойчивость и запас подтверждений.\n'
        if i==6:
            src+='''
def strengths(sid="A"):
    return clock49.call(lambda c: c.banks[sid].strengths() if sid in c.banks else [])
'''
        if i==9:
            src+='\n    print("Связи",bank63.strengths())\n'
        cells[i] = cell(cells[i]["cell_type"],src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v63.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

"""Compact CPU notebook for V60."""
import json
from build_v59_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V60 · Контекст и перенос
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All.
Сравниваем V59, след входа A, след победителей B, смесь C и смесь с отложенным
обучением D. Десять сидов, шесть тем. Скачай mara_v60.json после прогона.
""")
    src = "".join(cells[1]["source"]).replace("mara59-","mara60-")
    src = src.replace('folder / "diagnose_v59.py"', 'folder / "diagnose_v60.py"')
    src = src.replace('"diagnose_v59.py",','"diagnose_v60.py","diagnose_v59.py",')
    src = src.replace('"diagnose_v59",','"diagnose_v60","diagnose_v59",')
    cells[1] = cell("code",src.replace("from diagnose_v59","from diagnose_v60"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v60.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Тактов/с", report["timing"]["ticks_s"])
print("Затухание одного банка за 10 тактов, мкс",report["timing"]["decay_10_ticks_us"])
print("Изменение времени такта, %",round(report["timing"]["paired_overhead_pct"],2))
print(report["costs"])
for hold,rows in report["probes"].items():
    print("Торможение",hold,"· все значения в %")
    print("     знаком. новые слева чужой справа чужой синт.чужие")
    for name,r in rows.items():
        a=r["avg"]
        values=[a["cold"]["known"]]+[a[k]["novel"] for k in
                ("cold","left","shuffled_left","right","shuffled_right")]+[a["synthetic"]["different"]]
        print(f"{name:4}",*(f"{100*x:6.1f}" for x in values))
''')
    cells[3] = cell("markdown","""
## Проверка переноса
Измеряем совпадение победителя с обучающими фразами темы после сброса следа.
Слева и справа означают положение знакомых фраз относительно новой при обучении.
Чужой контекст взят из другой темы. Последний столбец показывает совпадения
между разными синтетическими классами. На графиках торможение длится два шага.
Время покоя включает 100 000 переходов и у D затухание одного банка за десять тактов.
""")
    src = "".join(cells[4]["source"]).split('bars("Тактов/с"')[0]
    cells[4] = cell("code",src+'''
for side,title in [("left","Контекст слева"),("right","Контекст справа")]:
    bars(title+" · совпадения, %",[(name+label,100*r["avg"][key]["novel"])
         for name,r in report["probes"]["2"].items()
         for key,label in [(side," свой"),("shuffled_"+side," чужой")]])
''')
    for i in range(5,10):
        src = "".join(cells[i]["source"]).replace("59","60")
        src = src.replace('precision="int4_sr")','precision="int4_sr", variant="D")')
        src = src.replace('fresh(precision=precision)','fresh(precision=precision, variant=variant)')
        if i==6:
            src += '''
def traces(sid="A"):
    return clock49.call(lambda core: core.banks[sid].state() if sid in core.banks else None)
'''
        if i==9:
            src = src.replace("Chunks60()",'Chunks60(variant="D",shift=2,beta=.65)')
            src = src.replace("learn=True)", "learn=True, isolated=False)")
            src = src.replace("vector,learn)", "vector,learn,isolated=isolated)")
        cells[i] = cell(cells[i]["cell_type"],src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v60.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

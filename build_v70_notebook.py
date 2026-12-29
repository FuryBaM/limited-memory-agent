"""Kaggle notebook for the cooperative attention experiment."""
import json
from build_v69_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V70 · Переключение внимания
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v70.json.
Четыре режима получают одинаковые сигналы на 40 сидах в трёх сценариях.
Один такт модели соответствует 0.1 секунды. Скорость CPU не измеряется.
""")
    src = "".join(cells[1]["source"]).replace("mara69-","mara70-")
    src = src.replace('folder / "diagnose_v69.py"', 'folder / "diagnose_v70.py"')
    src = src.replace('"diagnose_v69.py",','"diagnose_v70.py","diagnose_v69.py",')
    src = src.replace('"diagnose_v69",','"diagnose_v70","diagnose_v69",')
    cells[1] = cell("code",src.replace("from diagnose_v69","from diagnose_v70"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
from diagnose_v70 import prepared
report = evaluate()
out = work / "mara_v70.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
for name,rows in report["scenarios"].items():
    print(name,"· ожидание · p95 · готово % · смены · расход · балл · пик")
    for policy,row in rows.items():
        a = row["avg"]
        print(f'{policy:12} {a["wait"]:5.2f} {a["p95"]:6.2f} {100*a["completed"]:5.1f} {a["switches"]:6.1f} {a["energy"]:6.3f} {a["net"]:6.3f} {row["peak"]:3}')
''')
    cells[3] = cell("markdown","""
## Первые 60 тактов · первый сид
Цифра внутри полосы — номер задачи, одинаковые номера показывают её продолжение.
Пустая ячейка — простой. Serial завершает по порядку. Round robin даёт по такту
каждой задаче. Excitation выбирает сильнейший сигнал. Plastic учитывает
ожидание, усталость, оценки источника и энергию.
Steady — ровный поток, bursts — пакеты, reversal — смена полезности источников.
""")
    cells[4] = cell("code",'''
def timeline(name,rows):
    print(name)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 452 235">']
    for block in range(3):
        for i,(mode,row) in enumerate(rows.items()):
            y = 9+block*77+i*16
            parts.append(f'<text x="1" y="{y+11}" font-size="10">{mode}</text>')
            for k,j in enumerate(row["timeline"][block*20:block*20+20]):
                x = 76+k*18.6
                color = f"hsl({j*137%360},56%,77%)" if j else "#eee"
                parts.append(f'<rect x="{x}" y="{y}" width="18" height="15" fill="{color}"/>')
                if j:
                    parts.append(f'<text x="{x+9}" y="{y+11}" text-anchor="middle" font-size="10">{j}</text>')
    display(SVG("".join(parts)+"</svg>"))
for name,rows in report["scenarios"].items():
    timeline(name,rows)
''')
    for i in (5,6):
        cells[i] = cell(cells[i]["cell_type"],"".join(cells[i]["source"]).replace("69","70"))
    cells[10] = cell("markdown","""
## Ручной опыт · один квант
В отдельном экземпляре ядра уже выучено кольцо переходов. Добавляй задачи
через signal(номер состояния, глубина, возбуждение) и вызывай step().
Частичные суммы пользы и вреда сохраняются между тактами. По окончании можно
передать реальную оценку полезности задачи через agent.resolve(номер, польза, вред)
или снять задачу без оценки через agent.release(номер).
""")
    cells[11] = cell("code",'''
agent = prepared()
def signal(state,horizon,activation):
    return agent.signal(state,0,horizon,activation)
def step():
    agent.advance(.1)
    print("Такт",agent.ticks,"Внимание",agent.running,"Энергия",round(agent.energy,3))
    for j in agent.inspect_jobs():
        print(j["number"],f'{j["progress"]}/{j["horizon"]}',"польза",round(j["good"],3),
              "вред",round(j["bad"],3),"возвраты",j["resumes"])
signal(0,8,.8)
step()
signal(5,3,.95)
signal(2,6,.7)
step()
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v70.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

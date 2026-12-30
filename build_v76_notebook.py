"""Small Kaggle notebook with an isolated character diagnostic and a fresh chat."""
import json
import re
from build_v75_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V76 · Язык с нуля
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v76.json.
Слой учится предсказывать следующий символ. Диагностика использует отдельные экземпляры.
В конце создаётся чистое ядро для твоего диалога без фраз из проверки.
""")
    src = "".join(cells[1]["source"]).replace("mara75-","mara76-")
    src = src.replace('folder / "diagnose_v75.py"', 'folder / "diagnose_v76.py"')
    src = re.sub(r'"diagnose_v75.py",[^\n]*?"diagnose_v49.py"', '"diagnose_v76.py"',src)
    src = src.replace('"diagnose_v75",','"diagnose_v76","diagnose_v75",')
    cells[1] = cell("code",src.split("from diagnose_v75 import")[0]+'''
from diagnose_v76 import evaluate, fresh, Core76
from IPython.display import FileLink, display, SVG
''')
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v76.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
print("Весов",report["parameters"],"· байт",report["bytes"])
print("Тест ёмкости",report["coverage"])
for row in report["chat"]["turns"]:
    print(row["input"],"→",row["output"] or "…",row["source"])
for key,r in report["groups"].items():
    print(key,"· ненулевых весов в среднем",r["nonzero"])
    print("Набор · следующий символ · целиком · бит на символ")
    for split,v in r["curves"].items():
        print(split, f'{v["accuracy"][-1]:.2%}', f'{v["exact"][-1]:.2%}', round(v["bits"][-1],3))
''')
    cells[3] = cell("markdown","""
## Что именно удалось предсказать
Seen — знакомая фраза. Held — новая пара имени и знакомого глагола. В обоих случаях даны первые две буквы глагола.
Blind — та же новая пара без начальных букв. Для одного имени подходят разные ответы.
Novel — неизвестный глагол с двумя начальными буквами.
При оценке следующего символа каждый раз дан правильный предыдущий текст. При свободном продолжении модель использует свои символы.
""")
    cells[4] = cell("code",'''
def chart(key,title):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="540" height="264" viewBox="0 0 540 264"><rect width="540" height="264" fill="white"/>',
         f'<text x="10" y="20">{title}</text>']
    for i in range(5):
        y = 36+i*38
        p.append(f'<path d="M58 {y}H523" stroke="#ddd"/><text x="4" y="{y+4}" font-size="12">{100-i*25}%</text>')
    for i,(name,row) in enumerate(report["groups"]["natural"]["curves"].items()):
        color = ("#345484","#af510e","#00806a","#734691")[i]
        pts = " ".join(f"{65+j*90},{188-152*x}" for j,x in enumerate(row[key]))
        dash = "6 5" if i==1 else "none"
        p.append(f'<polyline points="{pts}" stroke-dasharray="{dash}" fill="none" stroke="{color}" stroke-width="3"/><text x="{65+i*115}" y="247" fill="{color}">{name}</text>')
    for i in range(6):
        p.append(f'<text x="{65+90*i}" y="212" text-anchor="middle">{i}</text>')
    display(SVG("".join(p)+"</svg>"))
chart("accuracy","Следующий символ · число проходов")
chart("exact","Точное продолжение · число проходов")
for row in report["groups"]["natural"]["examples"]:
    print(row["split"],row["prefix"],"→",repr(row["generated"]),"· цель",repr(row["target"]))
''')
    cells[5:] = [cell("markdown","""
## Своя Мара
Выполняй ask("фраза") в новой ячейке. predict("начало") читает прогноз без обучения и без решения о речи. save() сохраняет опыт, start("state76.json") восстанавливает его. Скачай снимок до завершения сессии Kaggle. Для следующего запуска можно передать путь к загруженному файлу из /kaggle/input.
"""),cell("code",'''
def start(path=None):
    global agent
    agent = Core76.load(work/path,backend="py") if path else fresh()
def ask(text):
    r = agent.hear(text)
    print("Мара",r.text or "…","·",r.source or "тишина")
    print("Алфавит",len(agent.language.alphabet),"· ненулевых весов",agent.language.nonzero(),"· энергия",round(agent.energy,3))
def predict(prefix):
    text,s = agent.language.complete(prefix)
    print("Продолжение",repr(text),"· поддержка",round(s,4))
def outcome(benefit,harm):
    token = agent.action_token("A")
    if token:
        agent.outcome("A",token,benefit,harm)
    else:
        print("Нет открытого действия")
def save(path="state76.json"):
    agent.save(work/path)
    link(work/path)
def rest(seconds=10):
    agent.advance(seconds)
start()
'''),cell("code",'''
# Примеры для отдельной ячейки. Подставь свои фразы.
# ask("Мой кот любит спать.")
# predict("Мой кот любит")
# ask("Мой кот любит")
# save()
''')]
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v76.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

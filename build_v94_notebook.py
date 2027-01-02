"""Kaggle CPU dialogue lab, no downloaded or pre-trained language model."""
import json
from build_v93_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V94 · Первые фразы
CPU · Internet для исходников · секрет GITHUB_TOKEN · Run All. Скачай mara_v94.json.
В каждой сцене обучение начинается с пустой памяти. Ни модели речи, ни готовый словарь скачивать не нужно.
Внизу есть отдельный чистый чат.
""")
    src = "".join(cells[1]["source"]).replace("mara93-","mara94-")
    src = src.replace('"diagnose_v93.py"','"diagnose_v93.py","diagnose_v94.py"')
    src = src.replace('"diagnose_v93",','"diagnose_v93","diagnose_v94",')
    src = src.replace("from diagnose_v93 import evaluate, AdaptiveReplay, MODES, POINTS",
                      "from diagnose_v94 import evaluate, fresh, Core94")
    cells[1] = cell("code",src)
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v94.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent==Path.cwd() else str(out)))
runs = report["runs"]
print("Точное совпадение · серий",len(runs))
labels = dict(cold="Тишина на старте",name="Имя",paraphrase="Перефразировка",phrase="Первое имя",
              other="Второе имя",question="Вопрос",bridge="Связь реплик",novel="Новая комбинация",
              mix="Без лишней детали",detail="Сохранение детали")
for k,v in report["summary"].items():
    print(labels[k],"· V89",v["v89"],"· короткий",v["short"],"· V94",v["v94"])
print("Исправление",report["correction_hits"])
print("Хотя бы одна инициатива",report["initiated"])
''')
    cells[3] = cell("markdown","""
## Дословный протокол
В новой комбинации проверяем, перенесёт ли модель дополнение «книгу» на другого читателя. Это проверка достраивания фразы, такое продолжение не следует из фактов однозначно.
У mix проверяем, перенесёт ли Мара на одного человека чужую деталь.
Для другого сида измени индекс в первой строке.
""")
    cells[4] = cell("code",'''
row = runs[0]
for k,v in row["dialogue"].items():
    print("\\n",labels[k])
    for t in v["v94"]["history"]:
        print("›", t["input"],"→", t["text"] or "…")
    print("›",v["v94"]["input"])
    for mode in ("v89","short","v94"):
        print(mode,v[mode]["text"] or "…",v[mode]["source"])
print("Символьный прогноз после Ри",row["letters"])
print("Без новой реплики",row["spontaneous"])
for k in ("before","off","on"):
    e = row["correction"][k]
    print(k,e["text"] or "…","· старый и новый веса",[round(v,4) for v in e["weights"]])
''')
    cells[5] = cell("markdown","""
## Свободный чат
Запусти ячейку ниже один раз. В следующей ячейке попробуй
`ask("Как тебя зовут?")`, `ask("Меня зовут Мара.")`, `ask("Как тебя зовут?")`.
Модель воспринимает соседние реплики как примеры диалога. Новый опыт меняет ответы.
Для сброса вызови start(). feedback(1,0) отмечает пользу, feedback(0,1) — вред.
rest(60) даёт минуту покоя. listen(12) даёт 12 возможностей заговорить без входящего текста.
save() и start("state94.json") сохраняют и восстанавливают память.
""")
    cells[6] = cell("code",'''
def start(path=None,seed=42):
    global agent
    agent = Core94.load(work/path,backend="py") if path else fresh(seed)
def ask(text):
    agent.advance(3)
    answer = agent.hear(text)
    print("Мара",answer.text or "…")
    print(answer.source,"· энергия",round(agent.energy,3),"· переходов",len(agent.speech.rows))
def feedback(benefit,harm):
    token = agent.action_token("A")
    if token:
        agent.outcome("A",token,benefit,harm)
        print(agent.last_modulation)
    else:
        print("Нет открытого действия")
def rest(seconds=60):
    agent.advance(seconds)
    print("Энергия",round(agent.energy,3),"· расход на реактивацию",round(agent.speech.cost,5))
def listen(seconds=12):
    for i in range(seconds):
        line = agent.listen()
        if line:
            print(i+1,"с · Мара",line)
def save(name="state94.json"):
    p = work/name
    agent.save(p)
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
start()
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v94.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

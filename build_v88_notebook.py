"""Dopamine ablation and interactive feedback."""
import json
from build_v87_notebook import ROOT,cell,notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V88 · Дофамин и след решения
CPU · Internet · GITHUB_TOKEN · Run All. Скачай mara_v88.json.
Сравниваем прямое подкрепление V87, отключённый дофаминовый вход к весам решения и V88 с этим входом.
Восемь тренировочных сидов и двадцать проверочных. Между эпизодами передаются только веса выбора.
""")
    src = "".join(cells[1]["source"]).replace("mara87-","mara88-")
    src = src.replace('"diagnose_v87.py"','"diagnose_v87.py","diagnose_v88.py"')
    src = src.replace('"diagnose_v87",','"diagnose_v87","diagnose_v88",')
    src = src.replace("from diagnose_v87 import evaluate, fresh, Core87, Policy",
                      "from diagnose_v88 import evaluate, fresh, Core88, DopaminePolicy")
    cells[1] = cell("code",src)
    src = "".join(cells[2]["source"]).replace("mara_v87","mara_v88")
    cells[2] = cell("code",src[:src.index("modes =")] + '''
modes = dict(direct87="V87",off="Без импульса",pulse="V88")
for m,title in modes.items():
    events = [r[m]["modulation"] for r in report["training"] if r[m]["modulation"]]
    print(title,"· исходов",sum(r[m]["feedback"] for r in report["training"]))
    if events:
        print("Импульсов",len(events),"· сумма |ΔW|",round(sum(e["dw"] for e in events),5))
''' + src[src.index("for name,row"):])
    cells[5] = cell("markdown","".join(cells[5]["source"]).replace("state87","state88") + """
После outcome видны ошибка ожидания rpe, уровень dopamine, свежий импульс pulse, полученный сигнал signal и сумма изменений весов выбора dw.
""")
    src = "".join(cells[6]["source"]).replace("Core87","Core88").replace("state87","state88")
    src = src.replace("Policy.restore(","DopaminePolicy(weights=")
    src = src.replace('agent.outcome("A",token,benefit,harm)','''agent.outcome("A",token,benefit,harm)
        print("Подкрепление",agent.last_modulation)''')
    cells[6] = cell("code",src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v88.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

"""Kaggle CPU diagnostics with isolated native rebuild."""
import json
from build_v77_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V78 · Цепочки ассоциаций и расход энергии
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v78.json.
Время в эксперименте задаётся через advance. Паузы проходят внутри модели.
""")
    src = "".join(cells[1]["source"]).replace("mara77-", "mara78-")
    src = src.replace('"diagnose_v77",', '"diagnose_v78","diagnose_v77",')
    src = src.replace('"diagnose_v77.py",', '"diagnose_v78.py","diagnose_v77.py",')
    src = src.replace('"diagnose_v77.py"]', '"diagnose_v77.py","diagnose_v78.py"]')
    src = src.replace('(folder / "diagnose_v77.py")', '(folder / "diagnose_v78.py")')
    cells[1] = cell("code", src.replace("from diagnose_v77", "from diagnose_v78").replace("Core77", "Core78"))
    cells[2] = cell("code", '''
report = evaluate()
out = work / "mara_v78.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
print("Прогнозы памяти · верно при 0, 1, 2, 3 переходах")
for name, row in report["chains"].items():
    print(name,row["correct"],"из",row["total"],"· ответов на неизвестные имена",row["unknown_emissions"])
for row in report["pacing"]:
    print(row["seconds"],"с · энергия", round(row["energy"],3),"· ΔW языка",round(row["language_dw"],3),
          "· верных прогнозов",row["predicted"],"· верных ответов",row["correct"],"· пауз",row["silent"],
          "· ошибок",row["total"]-row["correct"]-row["silent"],"· пик",row["peak"])
''')
    cells[3] = cell("markdown", """
## Два независимых опыта
Сверху показано восстановление слова по двум связям из утверждений. small ограничивает память 16 следами вместо 24.
reverse меняет соответствия выражений, broken разрывает связь. Глубина по горизонтали.
Снизу показана энергия после каждой из 24 фраз V77 и следующей паузы, в среднем по 20 сериям.
На каждом интервале проверяем 12 вопросов на независимых копиях одного состояния.
""")
    cells[4] = cell("code", '''
from statistics import mean
def plot(title, series):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 235" width="100%">',
         f'<text x="10" y="20">{title}</text>']
    for v in (0,.5,1):
        y=185-145*v
        p.append(f'<path d="M40 {y}h460" stroke="#ddd"/><text x="5" y="{y+4}">{v}</text>')
    for i, (label, values) in enumerate(series.items()):
        color = ["#166697","#c45c20","#218158","#9145aa"][i]
        pts=" ".join(f"{40+460*j/(len(values)-1)},{185-145*v}" for j,v in enumerate(values))
        p.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.5" stroke-dasharray="{16-i*3} {i*2}" fill="none"/>')
        p.append(f'<text x="{40+115*i}" y="228" fill="{color}">{label}</text>')
    for j in range(0,len(values),max(1,len(values)//6)):
        p.append(f'<text x="{37+460*j/(len(values)-1)}" y="204">{j+int(len(values)>4)}</text>')
    display(SVG("".join(p)+"</svg>"))
plot("Доля верных прогнозов · число переходов",
     {k:[x/v["total"] for x in v["correct"]] for k,v in report["chains"].items()})
plot("Энергия перед следующим входом · номер фразы",
     {str(p["seconds"])+" с":[mean(r["paced"][i]["history"][j]["energy"] if j<24 else r["paced"][i]["energy"]
      for r in report["runs"]) for j in range(1,25)] for i,p in enumerate(report["pacing"])})
''')
    cells[5] = cell("markdown", """
## Чистое ядро
ask учит, predict читает без записи, rest(seconds) даёт пройти времени.
save() сохраняет снимок. start("state78.json") восстанавливает его.
""")
    src = "".join(cells[6]["source"]).replace("Core77", "Core78").replace("state77", "state78")
    cells[6] = cell("code", src.replace("def predict(prefix):",'''    b = agent.metabolism.last
    print("ΔW языка",round(b.dw_language,4),"· ΔW всего",round(b.delta_w,4),"· расход на пластичность",round(b.plastic_burn,4))
def predict(prefix):'''))
    cells[7] = cell("code", '''
# for line in ("Барсик любит плавать.", "Барсик умеет читать.", "Реми любит нырять.",
#              "Реми нравится нырять.", "Тиму нравится бегать.", "Тиму по душе бегать."):
#     ask(line)
#     rest(5)
# predict("Что по душе Барсику?")
# ask("Что по душе Барсику?")
# save()
''')
    return doc


if __name__ == "__main__":
    (ROOT/"kaggle_v78.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n", encoding="utf8")

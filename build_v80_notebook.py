"""Kaggle V80, same CPU bootstrap with an isolated native build."""
import json
from build_v79_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V80 · Локальная пластичность
CPU · Internet · секрет GITHUB_TOKEN · Run All. Скачай mara_v80.json.
20 серий, по 10 утверждений. Два вопроса проверяются на независимых копиях.
Между первым и повторным вопросом проходит 5 секунд модельного времени без подсказок.
""")
    src = "".join(cells[1]["source"]).replace("mara79-", "mara80-")
    src = src.replace('"diagnose_v79",', '"diagnose_v80","diagnose_v79",')
    src = src.replace('"diagnose_v79.py",', '"diagnose_v80.py",')
    src = src.replace('"diagnose_v79.py"]', '"diagnose_v80.py"]')
    src = src.replace('(folder / "diagnose_v79.py")', '(folder / "diagnose_v80.py")')
    cells[1] = cell("code", src.replace("from diagnose_v79", "from diagnose_v80").replace("Core79", "Core80"))
    cells[2] = cell("code", '''
report = evaluate()
out = work / "mara_v80.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
for name,row in report["summary"].items():
    print(name, "· пик", row["peak"], "· изменение усиления", round(row["drift"],4))
    for k in ("first","repeat"):
        v = row[k]
        print(k, "· верно", v["correct"], "· тишина", v["silent"], "· ошибки",v["wrong"],
              "· прогноз",v.get("predicted","—"),"· возбуждение с записью", v.get("concurrent","—"))
''')
    cells[3] = cell("markdown", """
## Первая попытка и повтор
Доля верных произнесённых ответов среди всех вопросов. В V79 отдельно не считываем прогноз, чтобы не запускать дополнительный поиск.
В двух нижних строках меняется опыт. В одной соответствия поменяны местами, в другой разорвана цепочка.
""")
    cells[4] = cell("code", '''
labels = ["V79","V80","Без модуляции","Без распространения","Перестановка","Разрыв связи"]
p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 331" width="100%">']
for i,(name,label) in enumerate(zip(report["summary"],labels)):
    for j,(stage,color) in enumerate((("first","#2169a1"),("repeat","#ac5117"))):
        v = report["summary"][name][stage]
        pct = 100*v["correct"]/v["total"]
        y = 6+49*i+19*j
        if not j:
            p.append(f'<text x="3" y="{y+21}">{label}</text>')
        p.append(f'<rect x="180" y="{y}" width="{3*pct}" height="15" fill="{color}"/><text x="{186+3*pct}" y="{y+13}">{pct:.1f}%</text>')
p.append('<text x="180" y="321" fill="#2169a1">Первый вопрос</text><text x="350" y="321" fill="#ac5117">Повтор</text>')
display(SVG("".join(p)+"</svg>"))
''')
    cells[5] = cell("markdown", """
## Свободное общение
ask учит на внешней реплике. rest(5) даёт пройти пяти секундам. predict и recall читают память отдельно от диалога при полной проводимости.
save() сохраняет, start("state80.json") восстанавливает, start() начинает с чистой памяти.
""")
    src = "".join(cells[6]["source"]).replace("Core79","Core80").replace("state79","state80")
    cells[6] = cell("code", src.replace('print("Выбор и оценка",agent.last_operation)', '''if agent.activity80:
        a = agent.activity80
        print("Прогноз",a["prediction"] or "…","· глубина",a["depth"],"· поток",round(a["flux"],4),
              "· модуляция",round(a["modulation"],4),"· сдвиг усиления",round(a["drift"],5))'''))
    cells[7] = cell("code", '''
# for text in ("Барсик любит плавать.", "Барсик умеет читать.",
#              "Реми любит нырять.", "Реми нравится нырять.",
#              "Тиму нравится бегать.", "Тиму по душе бегать."):
#     ask(text)
#     rest(5)
# ask("Что по душе Барсику?")
# rest(5)
# ask("Что по душе Барсику?")
# save()
''')
    return doc


if __name__ == "__main__":
    (ROOT/"kaggle_v80.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n", encoding="utf8")

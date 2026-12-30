"""CPU notebook for delayed credit and paired energy budgets."""
import json
from build_v78_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V79 · Запись, поиск и экономия
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v79.json.
В 20 сериях контроллер получает оценку предыдущей операции по последнему слову следующей внешней реплики.
Дополнительная серия начинает с десяти знакомых утверждений. Вопросы заранее не показываются.
""")
    src = "".join(cells[1]["source"]).replace("mara78-", "mara79-")
    src = src.replace('"diagnose_v78",', '"diagnose_v79","diagnose_v78",')
    src = src.replace('"diagnose_v78.py",', '"diagnose_v79.py","diagnose_v78.py",')
    src = src.replace('"diagnose_v78.py"]', '"diagnose_v78.py","diagnose_v79.py"]')
    src = src.replace('(folder / "diagnose_v78.py")', '(folder / "diagnose_v79.py")')
    cells[1] = cell("code", src.replace("from diagnose_v78", "from diagnose_v79").replace("Core78", "Core79"))
    cells[2] = cell("code", '''
report = evaluate()
out = work / "mara_v79.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
print("Пик памяти", report["peak"])
for row in report["live"]:
    print(row["seconds"],"с", "со знакомыми фактами" if row["warm"] else "с нуля",
          "· энергия",round(row["energy"],3),"· запись",row["write"],"· поиск",row["search"],
          "· экономия",row["save"],"· ΔW языка",round(row["dw"],3))
    for op, c in row["credit"].items():
        print(op, "· лучше", c["improved"], "· хуже", c["worse"], "· всего", c["n"],
              "· среднее снижение ошибки", None if c["mean"] is None else round(c["mean"],5))
''')
    cells[3] = cell("markdown", """
## Выбор на одинаковых состояниях
По горизонтали доступная энергия, по вертикали доля выборов. В каждой точке пересчитываются заявки на тех же состояниях до проверки фактической стоимости записи.
Энергия живого ядра не меняется. Поиск означает дополнительное распространение ассоциаций.
Экономия допускает обычное чтение и речь. Графики показывают выбор операции, её пользу смотри выше.
""")
    cells[4] = cell("code", '''
for name,title in zip(("normal","equal","swapped"),("Обычные цены","Равные цены","Цены поменяли местами")):
    rows = report["paired"][name]
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 240" width="100%">',
         f'<text x="10" y="19">{title}</text>']
    for v in (0,.5,1):
        y=183-145*v
        p.append(f'<path d="M40 {y}h440" stroke="#ccc"/><text x="5" y="{y+4}">{v}</text>')
    for v in (0,.2,.35,.5,.75,1):
        p.append(f'<text x="{33+440*v}" y="203">{v}</text>')
    for i,(op,label,color) in enumerate((("write","Запись","#25699a"),("search","Поиск","#ba5223"),("save","Экономия","#188261"))):
        pts=" ".join(f"{40+440*r['energy']},{183-145*r[op]/report['total']}" for r in rows)
        p.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        p.append(f'<text x="{35+140*i}" y="230" fill="{color}">{label}</text>')
    display(SVG("".join(p)+"</svg>"))
''')
    cells[5] = cell("markdown", """
## Чистое ядро
ask подаёт внешнюю фразу. credit оценивает прошлую операцию. rest(5) даёт пройти пяти секундам.
predict и recall вручную читают память вне конкурса, без записи и списания. save() сохраняет снимок, start("state79.json") его загружает.
""")
    src = "".join(cells[6]["source"]).replace("Core78","Core79").replace("state78","state79")
    cells[6] = cell("code", src.replace("def predict(prefix):",'''    print("Выбор и оценка",agent.last_operation)
def predict(prefix):'''))
    cells[7] = cell("code", '''
# ask("Барсик любит плавать.")
# rest(5)
# ask("Барсик любит плавать.")
# ask("Что любит Барсик?")
# ask("Плавать.")
# save()
''')
    return doc


if __name__ == "__main__":
    (ROOT/"kaggle_v79.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n", encoding="utf8")

"""CPU notebook for transfer between descriptions."""
import json
from build_v76_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V77 · Как опыт меняет ответ
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All. Скачай mara_v77.json.
В 20 прогонах меняются порядок фактов и распределение действий между персонажами.
Модель видит только утверждения. Вопросы задаются на проверке.
""")
    src = "".join(cells[1]["source"]).replace("mara76-","mara77-")
    src = src.replace('"diagnose_v76",','"diagnose_v77","diagnose_v76",')
    src = src.replace("diagnose_v76.py","diagnose_v77.py").replace("from diagnose_v76","from diagnose_v77")
    cells[1] = cell("code",src.replace("Core76","Core77"))
    cells[2] = cell("code",'''
report = evaluate()
out = work / "mara_v77.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
def link(p):
    display(FileLink(p.name if p.parent==Path.cwd() else str(p)))
link(out)
print("Весов",report["parameters"],"· байт",report["bytes"])
d = report["dialogue"]
print("Чат · вопросов",d["total"],"· верно",d["correct"],"· тишина",d["silent"],
      "· другие ответы",d["total"]-d["correct"]-d["silent"],"· пик",d["peak"])
print("До решения о речи",d["predicted"],"· контроль на копиях с энергией 1,0",d["charged"])
for row in report["chat"]["history"]:
    print(row["input"],"→",row["output"] or "…","· прогноз на контрольный вопрос",row["prediction"] or "…",round(row["confidence"],3))
print(report["chat"]["question"],"→",report["chat"]["answer"] or "…",report["chat"]["source"])
''')
    cells[3] = cell("markdown","""
## Прогноз памяти и реальная речь
График показывает точность до решения о речи. Последняя строка учитывает и молчание ядра.
Для переноса используются другие формулировки, встречавшиеся только в описаниях других персонажей.
При замене фактов или перестановке связей засчитываются только пары с двумя правильными прогнозами.
""")
    cells[4] = cell("code",'''
s = report["scores"]
rows = [("Только V76",s["local"]),("Те же слова",s["literal"]),("Без переноса",s["ablated"]),
        ("Перенос",s["predicted"]),("Перестановка слов",s["reordered_result"]),
        ("Подмена фактов",s["swap"]),("Подмена связей",s["reverse"]),
        ("Новая формулировка",s["unseen_result"]),("Чат",d["correct"]/d["total"])]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="540" height="305" viewBox="0 0 540 305"><rect width="540" height="305" fill="white"/>']
for i,(name,value) in enumerate(rows):
    y = 12+32*i
    svg.append(f'<text x="5" y="{y+15}">{name}</text><rect x="185" y="{y}" width="265" height="18" fill="#ebeff2"/><rect x="185" y="{y}" width="{265*value}" height="18" fill="#087769"/><text x="458" y="{y+15}">{value:.1%}</text>')
display(SVG("".join(svg)+"</svg>"))
print("Доля непустых прогнозов для неизвестных имён",f'{s["unknown_emission"]:.1%}')
for x in report["runs"][0]["dialogue"]["turns"]:
    print(x["question"],"→",x["answer"] or "…","· цель",x["expected"],"·",x["source"])
''')
    cells[5] = cell("markdown","""
## Своя Мара · чистое ядро
ask учит на входной фразе и показывает решение ядра. predict показывает продолжение V76 и ассоциации V77 без обучения.
save() сохраняет состояние. Скачай файл перед завершением Kaggle. start("state77.json") загружает его обратно.
Снимок V76 можно загрузить через start с путём к файлу. Новая ассоциативная часть начнёт с нуля.
""")
    src = "".join(cells[6]["source"]).replace("Core76","Core77").replace("state76","state77")
    cells[6] = cell("code",src+'''
def recall(text):
    word,confidence = agent.language.recall(text)
    print("Ассоциация",word or "…","· поддержка",round(confidence,4))
    print("Без переноса",agent.language.recall(text,bridge=False)[0] or "…")
    print("Кандидаты",[(w,round(s,3)) for w,s in agent.language.candidates(text)[:4]])
''')
    cells[6] = cell("code","".join(cells[6]["source"]).replace("def outcome(", "    recall(prefix)\ndef outcome("))
    cells[7] = cell("code",'''
# Сними комментарии или введи собственные примеры в новой ячейке.
# ask("Барсик любит плавать.")
# ask("Реми любит нырять.")
# ask("Реми нравится нырять.")
# ask("Барсик умеет читать.")
# predict("Что нравится Барсику?")
# ask("Что нравится Барсику?")
# save()
''')
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v77.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

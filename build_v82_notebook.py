"""Kaggle diagnostic with a fresh build and a separate interactive core."""
import json
from build_v81_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V82 · Вернике, память и Брока
CPU · Internet · секрет GITHUB_TOKEN · Run All. Скачай mara_v82.json.
Десять описаний на каждый новый экземпляр. Вопрос повторяется через пять секунд без подсказки.
""")
    for i in (1,2,6):
        src = "".join(cells[i]["source"]).replace("81","82")
        if i==1:
            src = src.replace('"diagnose_v82.py"', '"diagnose_v81.py","diagnose_v82.py"')
            src = src.replace('(folder / "diagnose_v81.py","diagnose_v82.py").is_file()', 'all((folder / f).is_file() for f in ("diagnose_v81.py","diagnose_v82.py"))')
            src = src.replace('"diagnose_v82",','"diagnose_v81","diagnose_v82",')
        if i==6:
            src = src.replace("def predict(prefix):",'''    activity()
def activity():
    print("Источник",agent.areas.source,"· сумма активаций",
          {k:round(sum(v.values()),4) for k,v in agent.areas.state.items()})
def predict(prefix):''')
        cells[i] = cell("code", src)
    cells[3] = cell("markdown", """
## Доля вопросов с правильным ответом
Сравниваем V81 и V82. Затем оставляем путь через память, прямой путь и отключаем все три связи.
Перестановка меняет смысл выражений в примерах. При разрыве прежний ответ уже нельзя вывести, смотри число ошибок и пауз выше.
""")
    plot = "".join(cells[4]["source"]).split("\n",1)[1]
    cells[4] = cell("code",'''labels = ["V81","V82","Через память","Прямой путь","Без связей","Перестановка","Разрыв связи"]
''' + plot.replace("560 331","560 380").replace('y="321"','y="370"'))
    cells[5] = cell("markdown", """
## Свободное общение
ask("фраза") показывает речь и независимый прогноз памяти. rest(5) даёт пройти пяти секундам.
activity() читает активации Вернике (w), памяти (m) и Брока (b).
save() сохраняет состояние, start("state82.json") восстанавливает. В старых снимках связи между областями ещё не обучены.
""")
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v82.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n", encoding="utf8")

"""Mobile-friendly CPU notebook for testing V49."""
import json
from build_v48_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V49 · Внутренняя активность
Включите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU.
Сначала идут опыты в модельном времени. Последняя ячейка запускает пустую память с живыми часами.
Графики показывают активацию выученных переходов. Подпись — ранее наблюдавшееся продолжение.
""")
    code = "".join(cells[1]["source"]).replace("clock48", "clock49").replace("diagnose_v48", "diagnose_v49")
    code = code.replace('"diagnose_v47", "diagnose_v49"', '"diagnose_v47", "diagnose_v48", "diagnose_v49"')
    cells[1] = cell("code", 'if "clock48" in globals():\n    clock48.close()\n' + code)
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v49.json"
out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
for name in ("prompted", "isolated", "broken", "spontaneous", "fixed", "no_replay", "no_noise", "agreement", "rivalry"):
    r = report[name]
    print(name, "пики", dict(zip(r["labels"], (round(x,3) for x in r["peaks"]))))
    print("энергия потрачена", round(r["cost"],5), "конфликт", round(r["conflict"],3), "свидетельства сохранены", r["unchanged"])
print("Время пиков, с", report["prompted"]["peak_times"])
print("Выдуманные слова, пик последнего продолжения")
for r in report["invented"]:
    print(r["seed"], round(r["on"],3), round(r["off"],3), r["times"])
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Последовательность и покой
После примеров «собака → Барсик → плавать → вода → река» в первых двух опытах повторяется «собака».
В остальных опытах повторного входа нет. Серая заливка показывает глубину покоя.
В режиме fixed отключено изменение внутренних весов, в no_replay — дополнительное возбуждение от покоя.
""")
    cells[4] = cell("code", '''
def chart(name, title):
    print(title)
    r = report[name]
    rows = r["rows"]
    duration = len(rows)/10
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 192" font-family="sans-serif" font-size="13">',
         '<rect width="500" height="192" fill="white"/>']
    def points(values):
        return " ".join(f"{26+450*(i+1)/len(rows):.2f},{142-132*v:.2f}" for i,v in enumerate(values))
    depth = points(x["depth"] for x in rows)
    p.append(f'<polygon points="26,142 {depth} 476,142" fill="#dfe6ef"/>')
    for y in (0,.5,1):
        p.append(f'<path d="M26 {142-132*y}h450" stroke="#ccd4db"/><text x="1" y="{146-132*y}">{y:g}</text>')
    for t in range(5):
        p.append(f'<text x="{17+t*112}" y="159">{duration*t/4:g} с</text>')
    for i,(label,color) in enumerate(zip(r["labels"],["#065aa6","#bd4011","#018055","#7d34b2"])):
        pts = points(x["a"][i] for x in rows)
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        p.append(f'<text x="{30+i*115}" y="182" fill="{color}">{label}</text>')
    display(SVG("".join(p)+"</svg>"))
chart("prompted","После подсказки")
chart("isolated","Без распространения")
chart("spontaneous","80 секунд без подсказки")
chart("no_replay","Без возбуждения от покоя")
''')
    cells[5] = cell("markdown", """
## Живое ядро
ask("фраза") подаёт внешний вход. activity() только читает текущие активации.
Для короткого опыта можно выполнить последнюю ячейку. now() показывает состояние.
save() сохраняет память. stop() останавливает часы. start("state49.json") возобновляет работу.
Время выключенного процесса не учитывается. Повторный запуск ячейки с start() создаёт новую память.
""")
    live = "".join(cells[6]["source"]).replace("48","49").replace("from mara.realtime49", "from mara.realtime48")
    cells[6] = cell("code", live + '''
def activity(sid="A"):
    for r in clock49.call(Core49.activity, sid):
        print(r["cue"], "→", r["prediction"], "активация", round(r["activation"],4),
              "усиление", round(r["facilitation"],4))
''')
    cells.append(cell("code", '''
# Необязательная демонстрация. Снимите комментарии для запуска.
# for word in ("собака", "Барсик", "плавать", "вода", "река"):
#     ask(word)
# activity()
'''))
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v49.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n",
                                             encoding="utf-8")

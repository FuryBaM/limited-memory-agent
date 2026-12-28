"""Lightweight V48 notebook with deterministic experiments and a live local clock."""
import json
from build_v47_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown", """
# Мара V48 · Внутреннее время
Включите Internet и доступ к GITHUB_TOKEN. Run All работает на CPU без загрузки весов.
Сначала моделируем 240 секунд ускоренно. Последняя ячейка запускает отдельное ядро в реальном времени.
Фоновые часы действуют, пока работает эта сессия Kaggle. Команда stop() останавливает их.
""")
    code = "".join(cells[1]["source"]).replace("diagnose_v47", "diagnose_v48")
    code = code.replace('"diagnose_v48.py", "diagnose_v45.py", "diagnose_v44.py", "diagnose_v42.py"', '"diagnose_v48.py"')
    code = code.replace('"diagnose_v46", "diagnose_v48"', '"diagnose_v46", "diagnose_v47", "diagnose_v48"')
    cells[1] = cell("code", 'if "clock48" in globals():\n    clock48.close()\n' + code.replace("evaluate, fresh, state", "evaluate, fresh, status"))
    cells[2] = cell("code", '''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v48.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
for name in ("quiet","control","sustained"):
    print(name, "входы в покой, с", report[name]["entries"])
for name in ("expected","unexpected"):
    r = report[name]
    print(name, "глубина до, сразу и через 3 с", *[round(r[k]["depth"], 3) for k in ("before","after","later")])
for name in ("uniform","bursts"):
    r = report[name]
    print(name, "ответов", r["replies"], "энергия на 48-й секунде", round(r["end"]["energy"], 3))
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
''')
    cells[3] = cell("markdown", """
## Динамика в тишине и под нагрузкой
Глубина покоя выше 0,5 используется только для подсчёта эпизодов. В контрольном опыте убрана обратная связь глубины.
""")
    cells[4] = cell("code", '''
for name, label in (("quiet","Тишина"), ("control","Тишина без обратной связи"), ("sustained","Одна реплика в секунду")):
    print(label)
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 184" font-family="sans-serif" font-size="12">',
         '<rect width="500" height="184" fill="white"/>']
    for y in (0,.5,1):
        p.append(f'<path d="M25 {142-132*y}h450" stroke="#ccd4db"/><text x="1" y="{146-132*y}">{y:g}</text>')
    for t in (0,60,120,180,240):
        p.append(f'<text x="{21+t*1.875}" y="158">{t} с</text>')
    for i,(key,title,color) in enumerate([("energy","Энергия","#075985"),("pressure","Аденозин","#c2410c"),("depth","Глубина покоя","#047857")]):
        pts = " ".join(f"{25+r['seconds']*1.875},{142-132*r[key]}" for r in report[name]["rows"])
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        p.append(f'<text x="{30+150*i}" y="179" fill="{color}">{title}</text>')
    display(SVG("".join(p)+"</svg>"))
''')
    cells[5] = cell("markdown", """
## Живая Мара
Запустите now(), подождите минуту и снова вызовите now(). Состояние обновляется между вызовами.
Для диалога используйте ask("Привет"). После ответа доступна outcome(1, 0).
Сохранение — save(). Остановка — stop(). Для продолжения из файла вызовите start("state48.json").
Время выключенного процесса не учитывается. Повторный запуск следующей ячейки создаёт чистое ядро.
""")
    cells[6] = cell("code", '''
from mara.realtime48 import LiveClock
from mara.dialogue48 import Core48

def start(path=None):
    global clock48
    if "clock48" in globals():
        clock48.close()
    core = Core48.load(work / path, backend="py") if path else fresh()
    clock48 = LiveClock(core).start()

def now():
    print({k:round(v, 3) for k,v in clock48.call(status).items()})

def ask(text, sid="A"):
    turn = clock48.call(Core48.hear, text, sid)
    print("Мара", turn.text or "…", turn.source)
    for m in turn.measurements:
        print(m)
    now()

def outcome(benefit, harm, sid="A"):
    def settle(core):
        token = core.action_token(sid)
        if token:
            core.outcome(sid, token, benefit, harm)
        else:
            print("Нет незакрытого действия")
    clock48.call(settle)
    now()

def save(path="state48.json"):
    clock48.call(Core48.save, work / path)

def stop():
    clock48.close()

start()
now()
''')
    return doc


if __name__ == "__main__":
    (ROOT / "kaggle_v48.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1)+"\n",
                                             encoding="utf-8")

"""Small CPU notebook for signed links between V61 chunks."""
import json
from build_v61_notebook import ROOT, cell, notebook as previous


def notebook():
    doc = previous()
    cells = doc["cells"]
    cells[0] = cell("markdown","""
# Мара V62 · Связи между чанками
Kaggle CPU · Internet и секрет GITHUB_TOKEN · Run All.
После запуска скачай mara_v62.json. Веса направленных связей хранятся в INT4.
На 40 сидах сравниваем обученную сеть, отключение связей и перестановку номеров узлов.
""")
    src = "".join(cells[1]["source"]).replace("mara61-","mara62-")
    src = src.replace('folder / "diagnose_v61.py"', 'folder / "diagnose_v62.py"')
    src = src.replace('"diagnose_v61.py",','"diagnose_v62.py","diagnose_v61.py",')
    src = src.replace('"diagnose_v61",','"diagnose_v62","diagnose_v61",')
    cells[1] = cell("code",src.replace("from diagnose_v61","from diagnose_v62"))
    cells[2] = cell("code",'''
from IPython.display import FileLink, display, SVG
report = evaluate()
out = work / "mara_v62.json"
out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf8")
display(FileLink(out.name if out.parent == Path.cwd() else str(out)))
print("Тактов/с",report["timing"]["ticks_s"])
print("Диалог",report["costs"])
r = report["probes"]
print("Занято блоков из 8",round(r["mean_blocks"],2))
stream = report["stream"]
print("Непрерывный поток · балл, %")
for name,rows in stream["avg"].items():
    print(name,{m:round(100*v["hit"],1) for m,v in rows.items()})
print("Строгая проверка в потоке",stream["strict_n"],stream["strict"])
print("Отдельные пары")
print("Строгая проверка цепочек",r["strict_n"],"сравнений",r["strict"])
for name,rows in r["avg"].items():
    print(name,"· балл и доля ничьих, %")
    for mode,a in rows.items():
        print(f'{mode:10} {100*a["hit"]:5.1f} {100*a["ties"]:5.1f}')
''')
    cells[3] = cell("markdown","""
## Что измеряем
Учим A → B и B → C отдельно и в потоке без сброса между парами. После очистки следов сравниваем
отклик нужного блока с откликом блока чужой цепочки. Ничья даёт половину балла.
Direct проверяет один шаг, chain два, variant другую форму первого слова.
В строгой проверке все три блока разные. Для цели и отвлекающего варианта
исключены прямые переходы от A при обучении и прямые связи в итоговой матрице.
В опытах ниже на вход подаются номера победителей для проверки механики без текста.
""")
    src = "".join(cells[4]["source"]).split("for group,title")[0]
    cells[4] = cell("code",src+'''
for name,rows in r["avg"].items():
    bars(name+" · парный балл, %",[(m,100*a["hit"]) for m,a in rows.items()])
def lines(title,rows,lo,hi):
    print(title)
    p=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 165">',
       '<path d="M25 10V135H385" stroke="gray" fill="none"/>']
    for j,color in enumerate(["#17659b","#cc5522","#008565","#8651b8"][:len(rows[0])]):
        pts=" ".join(f"{25+360*i/(len(rows)-1)},{135-125*(row[j]-lo)/(hi-lo)}" for i,row in enumerate(rows))
        p.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2" fill="none"/>')
        p.append(f'<text x="{40+85*j}" y="155" fill="{color}" font-size="12">Блок {j+int(hi>1)}</text>')
    display(SVG("".join(p)+"</svg>"))
lines("Смена продолжения 1 → 2 → 1 каждые 10 показов · вес от −7 до 7",report["reversal"],-7,7)
lines("Активность в покое · 0–12 тактов, от −1 до 1",[a[:4] for a in report["wave"]["activity"]],-1,1)
''')
    for i in range(5,10):
        src = "".join(cells[i]["source"]).replace("61","62")
        if i==5:
            src+='\nlinks() показывает матрицу весов и текущую активность.\n'
        if i==6:
            src+='''
def links(sid="A"):
    def read(core):
        bank=core.banks.get(sid)
        if bank:
            return bank.links.matrix(),list(bank.links.activity)
    return clock49.call(read)
'''
        if i==9:
            src+='\n    print("Исходящие веса",bank62.links.matrix()[i])\n'
        cells[i] = cell(cells[i]["cell_type"],src)
    return doc


if __name__=="__main__":
    (ROOT/"kaggle_v62.ipynb").write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+"\n",encoding="utf8")

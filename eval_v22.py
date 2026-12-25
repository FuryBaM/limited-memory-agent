"""Two offline reading histories, identical V19 input transcript."""
from pathlib import Path
from eval_v19 import messages
from mara import SocialCore, respond
from mara.adapter import StructuralInputAdapter

ROOT = Path(__file__).parent / 'v22'


def replay(name, backend='auto'):
    c = SocialCore.load(ROOT.parent / 'v19/learned-42.json',backend=backend)
    c.ingest_text((ROOT / (name + '.txt')).read_text(encoding='utf-8'))
    rows = []
    for sid, text in messages():
        d, line = respond(c, dict(speaker_id=sid, features=StructuralInputAdapter().extract(text)))
        trace = c.memory.speakers[sid].pending_turn
        fid = trace.frame_id if trace else None
        rows.append((sid, text, c.field.last_action or d.mode, c.energy, d.prev_delta, fid, line))
    return c, rows


def report():
    runs = [replay(name) for name in ('technical', 'casual')]
    print('# V22 — две копии learned-42.json\n')
    print('Входы взяты из v19/input.txt. Номер перед ответом обозначает рамку внутри своего корпуса. '
          'Прочерк означает отсутствие рамки. Исход относится к предыдущему действию.\n')
    print('| ID | Вход | Действие | Энергия | Δ | Технический | Разговорный |')
    print('|---|---|---|---|---|---|---|')
    for a,b in zip(runs[0][1], runs[1][1], strict=True):
        assert a[:5] == b[:5]
        sid, text, action, energy, delta = a[:5]
        value = '—' if delta is None else f'{delta:+.3f}'
        print(f'| {sid} | {text} | {action} | {energy:.3f} | {value} | '
              f'{a[5] or "—"} {a[6]} | {b[5] or "—"} {b[6]} |')
    for name,(c,_) in zip(('technical','casual'),runs):
        print(f'\n## {name}.txt\n')
        print('До диалога все оценки и heat равны нулю. Последний незакрытый ход не получает оценки.\n')
        print('| ID | Конструкция | Применений | Heat | Ненулевые оценки |')
        print('|---|---|---|---|---|')
        for f in c.broca_frames.entries.values():
            scores = ', '.join(f'{k} {v:+.4f}' for k,v in f.action_scores.items() if v)
            print(f'| {f.frame_id} | {" ".join(f.pattern)}{f.punct} | {f.uses} | {f.heat:.4f} | {scores} |')


if __name__ == '__main__':
    report()

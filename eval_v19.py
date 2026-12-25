"""Replay a recorded CLI conversation with untouched inputs and no feedback."""
from pathlib import Path
import json
from mara import SocialCore, respond
from mara.adapter import StructuralInputAdapter

ROOT = Path(__file__).parent / 'v19'


def messages():
    for line in (ROOT / 'input.txt').read_text().splitlines():
        if line.startswith('/кто '):
            sid = line.split()[1]
        elif not line.startswith('/'):
            yield sid, line


def replay():
    c = SocialCore.load(ROOT / 'learned-42.json')
    rows = []
    for sid, text in messages():
        f = StructuralInputAdapter().extract(text)
        d, reply = respond(c, dict(speaker_id=sid, features=f))
        rows.append(dict(sid=sid, text=text, reply=reply, energy=c.energy,
                         action=c.field.last_action or d.mode, delta=c.field.prev_delta,
                         reason=getattr(c.field, 'delta_reason', '-'),
                         word=c.lexicon.entries['скрипт'].expected_delta,
                         habit=c.habits.dominant()))
    return c, rows


if __name__ == '__main__':
    c, rows = replay()
    print(json.dumps(dict(rows=rows, habits=c.habits.weights()), ensure_ascii=False, indent=2))

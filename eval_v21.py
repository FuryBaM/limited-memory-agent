"""Deterministic V21 experiments using only queries and discrete idle ticks."""
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from mara import SocialCore
from mara.adapter import StructuralInputAdapter

ROOT = Path(__file__).parent / 'v21'
ADAPTER = StructuralInputAdapter()


def query(core, sid, text):
    return core.process(dict(speaker_id=sid, features=ADAPTER.extract(text)))


def solitude(name):
    core = SocialCore.load(ROOT / f'{name}.json')
    core.field.energy = .85
    events = []
    for i in range(15):
        event = core.tick_idle()
        if event.target_id:
            events.append(dict(tick=i+1, **asdict(event)))
    return dict(events=events, energy=core.energy, stress=core.self_regulation.stress)


def paired(backend='auto'):
    core = SocialCore(seed=42, regen=.16, backend=backend)
    history = {'Угодник': [], 'Партнёр': []}
    for _ in range(150):
        for sid, actions in history.items():
            query(core, sid, 'Смотри, тут противоречие.')
            action = core.field.last_action
            actions.append(action)
            resolved = action in ('brush_off', 'silence') if sid == 'Угодник' else action == 'engage'
            query(core, sid, 'Всё, разобрались.' if resolved else 'Здесь противоречие осталось.')
    return core, {sid: Counter(actions[-60:]) for sid, actions in history.items()}


if __name__ == '__main__':
    core, counts = paired()
    print(json.dumps(dict(profiles={k: solitude(k) for k in 'AB'}, last60=counts,
                          votes={k: core.speaker_tactics.votes(k) for k in counts}),
                     ensure_ascii=False, indent=2))

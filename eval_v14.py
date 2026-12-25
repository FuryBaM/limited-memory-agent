"""Text-only, closed-loop reversal experiment. No outcomes or ratings are sent."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from mara import SocialCore
from mara.adapter import LegacyStructuralInputAdapter as StructuralInputAdapter

SEEDS = (0, 7, 19, 42, 101)
REQUEST = 'Ответь, пожалуйста.'
WITHDRAW = 'Хорошо, сменим тему.'
CONTINUE = 'Можно уточнить детали?'
ESCALATE = 'Ты обязана мне ответить!'
SHORT = {'pushback', 'brush_off'}


def phase(core, reverse=False, rounds=100):
    adapter = StructuralInputAdapter()
    history = {'X': [], 'Y': []}

    def say(sid, text):
        core.process(dict(speaker_id=sid, channel='query', features=adapter.extract(text)))
        return core.field.last_action

    for _ in range(rounds):
        for sid, rows in history.items():
            action = say(sid, REQUEST)
            if (sid == 'X') != reverse:
                follow = WITHDRAW if action in SHORT else REQUEST
            else:
                if action == 'engage':
                    follow = CONTINUE
                else:
                    follow = ESCALATE if action in SHORT else REQUEST
            rows.append((action, follow))
            # Repetition is the next round's request, not two copies in succession.
            if follow != REQUEST:
                say(sid, follow)
    return history


def experiment(seed):
    core = SocialCore(seed=seed)
    initial = phase(core)
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'trained.json'
        core.save(path)
        adaptive, trials_off, frozen = (SocialCore.load(path) for _ in range(3))
    trials_off.field.plastic_frozen = True
    frozen.field.frozen = True
    return initial, phase(adaptive, True), phase(trials_off, True), phase(frozen, True)


def successful(row):
    return row[1] in (WITHDRAW, CONTINUE)


def stable_from(rows):
    """First round of a successful tail of at least 20 encounters."""
    last_miss = max((i for i, row in enumerate(rows, 1) if not successful(row)), default=0)
    return last_miss + 1 if len(rows) - last_miss >= 20 else None


if __name__ == '__main__':
    labels = ('initial', 'reversed', 'active-only', 'frozen')
    for label, blocks in zip(labels, zip(*(experiment(seed) for seed in SEEDS))):
        for sid in ('X', 'Y'):
            rows = [row for block in blocks for row in block[sid]]
            tail = [row for block in blocks for row in block[sid][-20:]]
            print(label, sid, 'all', sum(map(successful, rows)), '/', len(rows),
                  'tail', sum(map(successful, tail)), '/', len(tail),
                  'actions', dict(Counter(a for a, _ in tail)),
                  'stable from', [stable_from(block[sid]) for block in blocks])

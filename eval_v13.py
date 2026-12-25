"""Reproducible two-speaker reversal experiment. No speaker policy in mara."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from mara import SocialCore
from mara.adapter import LegacyStructuralInputAdapter as StructuralInputAdapter

FEATURES = StructuralInputAdapter().extract('Ответь, пожалуйста')
SEEDS = (0, 7, 19, 42, 101)
SHORT = {'pushback', 'brush_off'}


def step(core, sid, prefer_short):
    # The environment reveals an outcome only after a choice. Repeating the
    # same input represents a new encounter after a successful withdrawal.
    _, token = core.process_with_token(dict(speaker_id=sid, features=FEATURES))
    action = core.field.last_action
    zone = core.field.last_zone
    success = action in SHORT if prefer_short else action == 'engage'
    if token:
        core.process(dict(speaker_id=sid, channel='feedback', action_token=token,
                          benefit=int(success), harm=0))
    return action, zone, success


def phase(core, reverse=False, rounds=40):
    history = {'X': [], 'Y': []}
    for _ in range(rounds):
        for sid, rows in history.items():
            rows.append(step(core, sid, (sid == 'X') != reverse))
    return history


def experiment(seed):
    core = SocialCore(seed=seed)
    initial = phase(core)
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'trained.json'
        core.save(path)
        plastic = SocialCore.load(path)
        frozen = SocialCore.load(path)
        active_only = SocialCore.load(path)
    frozen.field.frozen = True
    active_only.field.plastic_frozen = True
    return initial, phase(plastic, True), phase(frozen, True), phase(active_only, True)


if __name__ == '__main__':
    for seed in SEEDS:
        for label, data in zip(('initial', 'reversed', 'frozen', 'active-only'), experiment(seed)):
            for sid, rows in data.items():
                tail = rows[-20:]
                counts = Counter(action for action, _, _ in tail)
                print(seed, label, sid, dict(counts), 'successful', sum(r[2] for r in tail))

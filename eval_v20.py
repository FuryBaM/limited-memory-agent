"""Fixed-seed dialogue experiments. No manually supplied outcomes."""
from collections import Counter
from dataclasses import asdict
import json

from mara import SocialCore, respond
from mara.adapter import StructuralInputAdapter
from eval_v19 import ROOT, messages


def ask(core, text, sid='X'):
    return core.process(dict(speaker_id=sid, features=StructuralInputAdapter().extract(text)))


def pressure(withdraw, rounds=300):
    c = SocialCore(seed=42)
    actions = []
    for _ in range(rounds):
        d = ask(c, 'маркер')
        actions.append(c.field.last_action)
        if withdraw and d.intent == 'pushback':
            ask(c, 'Отложим это до завтра', 'Y')
    return c, actions


def transfer(regulator, enabled, energy=.5):
    # Transplant only the internal map into an otherwise identical fresh core.
    # Use a deep copy to avoid updating the donor.
    from copy import deepcopy
    c = SocialCore(seed=42)
    c.field.energy = energy
    c.self_regulation = deepcopy(regulator)
    c.self_regulation.enabled = enabled
    d = ask(c, 'Сверим показания', 'new')
    return dict(action=c.field.last_action, trust=d.trust_level, assoc=c.field.assoc_score,
                controls=asdict(c.last_controls))


def phase(enabled=True):
    task = 'Тут противоречие в расчётах.'
    c = SocialCore(seed=42)
    before = []
    for _ in range(40):
        ask(c, task)
        before.append(c.field.last_action)
        ask(c, 'Сверили цифры. Всё совпало.')
    prior = [p.weight for (_, a), p in c.field.active.items() if a == 'engage']
    c.self_regulation.enabled = enabled
    actions = []
    for _ in range(300):
        d = ask(c, task)
        actions.append(c.field.last_action)
        if d.intent == 'pushback':
            ask(c, 'Отложим это до завтра')
    reg = c.self_regulation
    return dict(before=Counter(before), prior=prior, first=Counter(actions[:60]),
                last=Counter(actions[-60:]), stress=reg.stress,
                pushback=[p.weight for (_, a), p in c.field.active.items() if a == 'pushback'],
                effective=asdict(reg.effective(reg.context(c.energy, .9, 'neutral'))))


def replay():
    c = SocialCore.load(ROOT/'learned-42.json')
    rows = []
    for sid, text in messages():
        d, reply = respond(c, dict(speaker_id=sid, features=StructuralInputAdapter().extract(text)))
        rows.append(dict(sid=sid, text=text, reply=reply, energy=c.energy,
                         action=c.field.last_action or d.mode, delta=d.prev_delta,
                         stress=c.self_regulation.stress, slots=len(c.self_regulation),
                         cost=c.reconfig_cost, controls=asdict(c.last_controls)))
    return c, rows


def summary():
    c, rows = replay()
    result = dict(rows=rows, slots=[[ctx, axis, asdict(s)] for (ctx,axis),s in c.self_regulation.slots.items()],
                  phase=phase(), phase_off=phase(False))
    for withdraw in (True, False):
        c, actions = pressure(withdraw)
        reg = c.self_regulation
        result['A' if withdraw else 'B'] = dict(
            last=Counter(actions[-60:]), changes=reg.changes, stress=reg.stress,
            transfer=transfer(reg, True), ablation=transfer(reg, False),
            sweep=[(i/10, transfer(reg, True, i/10)['action'],
                    transfer(reg, False, i/10)['action']) for i in range(1, 11)],
            slots=[[ctx, axis, asdict(s)] for (ctx,axis),s in reg.slots.items()])
    return result


if __name__ == '__main__':
    print(json.dumps(summary(), ensure_ascii=False, indent=2))

"""V20 local chat and legacy V10 evaluation fixtures."""
from pathlib import Path
from mara.regulation import AXES as REGULATORS
from mara.adapter import InputAdapter, StructuralInputAdapter
from random import Random

from mara import SocialCore, ObservationInput, respond, render_self_report
from mara.world import grow_emergent


def packet(sid, scenario, rng):
    features = {'intent':'request','tone':'respectful'}
    b,h = 1.,0.
    if scenario=='манипуляция':
        features = {'pressure':'debt','contradiction':True}
        b,h = 0.,1.
    elif scenario=='качели':
        h = float(rng.random()<.5)
        b = 1-h
    elif scenario=='пауза':
        features = {}
        b,h = .5,.5
    elif scenario!='норма':
        raise ValueError('unknown scenario')
    return ObservationInput(sid,'passive',None,features,b,h)


def grow_session(path, steps, seed):
    core = SocialCore.load(path) if path.exists() else SocialCore(seed=seed)
    counts = grow_emergent(core, steps, seed)
    report = core.build_self_report()
    core.save(path)
    print(f'[мир] steps={steps} seed={seed} active={report.active_count}/800 '
          f'plastic={report.plastic_count}/{core.field.plastic_capacity} '
          f'energy={core.energy:.3f} selectivity_ratio={report.selectivity_ratio:.3f} '
          f'pruned={report.pruned_count} memory_peak={core.memory.peak}/200')
    for channel, actions in counts.items():
        visits = sum(actions.values())
        share = actions['engage'] / visits if visits else 0.
        print(f'{channel} engage={actions["engage"]}/{visits} ({share:.1%})')
    print(render_self_report(report))


def chat(state=None, adapter: InputAdapter | None = None):
    path = Path(state) if state else None
    core = SocialCore.load(path) if path and path.exists() else SocialCore()
    adapter = adapter if adapter is not None else StructuralInputAdapter()
    sid = 'A'
    print('/кто ID   /сеанс   /опыт   /слова   /речь   /я   /исход benefit harm   /сохранить   /выход')
    try:
        while True:
            cmd = input(f'{sid}> ').strip()
            if cmd == '/выход':
                break
            if not cmd:
                continue
            if cmd.startswith('/кто ') and 0 < len(cmd[5:].strip()) <= 128:
                sid = cmd[5:].strip()
                continue
            if cmd == '/сеанс':
                if sid in core.memory.speakers:
                    print('[стенд] trust=%.3f' % core.new_session(sid))
                continue
            if cmd == '/я':
                reg = core.self_regulation
                trust = core.memory.speakers[sid].trust if sid in core.memory.speakers else .9
                association = core.field.assoc_band if sid in core.memory.speakers else 'neutral'
                ctx = reg.context(core.energy, trust, association)
                current = reg.effective(ctx)
                print(f'Саморегуляция {len(reg)}/100  stress={reg.stress}  перестроек={reg.changes}')
                for axis in REGULATORS:
                    print(f'{axis:16} {getattr(current, axis):+.3f}')
                print('контекст | ось | offset | heat | n')
                hot = sorted(reg.slots.items(), key=lambda item: -item[1].heat)
                for (context, axis), slot in hot[:10]:
                    print(f'{"/".join(context)} | {axis} | {slot.offset:+.2f} | '
                          f'{slot.heat:.3f} | {slot.observations}')
                continue
            if cmd == '/речь':
                rows = sorted(core.habits.weights(), key=lambda row: -row[2])
                print(f'Привычки {len(rows)}/{core.habits.capacity}   habit={core.habits.dominant()}')
                for key, score, heat, hits in rows:
                    print(f'  {key} score={score:+.3f} heat={heat:.2f} hits={hits}')
                continue
            if cmd == '/слова':
                report = core.build_self_report()
                for label, words in [('Минус', report.negative_tokens), ('Плюс', report.positive_tokens)]:
                    print(label)
                    if not words:
                        print('  —')
                    for word in words:
                        entry = core.lexicon.entries[word]
                        print(f'  {word} expected_delta={entry.expected_delta:+.3f} heat={entry.heat:.2f}')
                continue
            if cmd == '/опыт':
                print(render_self_report(core.build_self_report()))
                continue
            if cmd == '/сохранить':
                if path:
                    core.save(path)
                    print('[стенд] Сохранено')
                else:
                    print('[стенд] Укажите --state при запуске')
                continue
            if cmd.split()[0] == '/исход':
                token = core.action_token(sid)
                if not token:
                    print('[стенд] Нет открытого действия')
                    continue
                try:
                    b, h = map(float, cmd.split()[1:])
                    obs = ObservationInput(sid, 'feedback', token, {}, b, h)
                except ValueError:
                    print('[стенд] Введите два числа от 0 до 1')
                    continue
                v, text = core.process(obs), ''
            elif cmd.startswith('/'):
                print('[стенд] Неизвестная команда')
                continue
            else:
                v, text = respond(core, ObservationInput(sid, features=adapter.extract(cmd)))
            brain = core.field.diagnostics()
            delta = '-' if brain['prev_delta'] is None else f'{brain["prev_delta"]:+.2f}'
            print(f'[стенд] {sid} trust={v.trust_level:.3f} mode={v.mode} intent={v.intent} '
                  f'allow_speech={v.allow_speech} used={core.memory.used} '
                  f'active={brain["active"]}/800 plastic={brain["plastic"]}/{brain["plastic_capacity"]} '
                  f'energy={core.energy:.2f} assoc={brain["assoc_band"][:3]}({brain["assoc_score"]:+.2f}) '
                  f'lex={len(core.lexicon)}/{core.lexicon.capacity} action={brain["action"] or "-"} zone={brain["zone"] or "-"} '
                  f'habit={core.habits.dominant()} prev_delta={delta}({v.delta_reason}) pruned={brain["pruned"]} '
                  f'stress={core.self_regulation.stress} self=guard:{core.last_controls.energy_guard:+.2f},'
                  f'shift:{core.last_controls.stress_shift:+.2f} cost={core.reconfig_cost:.3f}')
            if text:
                print(text)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if path:
            core.save(path)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--chat', action='store_true')
    mode.add_argument('--grow', type=int, metavar='N', help='Число шагов в мире')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--state', type=Path)
    args = parser.parse_args()
    if args.grow is not None:
        if not args.state:
            parser.error('--grow требует --state для сохранения результата')
        if args.grow < 0 or not 0 <= args.seed < 2**63:
            parser.error('Ожидаются N >= 0 и 0 <= seed < 2**63')
        try:
            grow_session(args.state, args.grow, args.seed)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.chat:
        chat(args.state)
    else:
        parser.print_help()

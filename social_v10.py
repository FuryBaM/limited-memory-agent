"""V14 local chat and legacy V10 evaluation fixtures."""
from pathlib import Path
from mara.adapter import InputAdapter, StructuralInputAdapter
from random import Random

from mara import SocialCore, ObservationInput, respond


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


def chat(state=None, adapter: InputAdapter | None = None):
    path = Path(state) if state else None
    core = SocialCore.load(path) if path and path.exists() else SocialCore()
    adapter = adapter if adapter is not None else StructuralInputAdapter()
    sid = 'A'
    print('/кто ID   /сеанс   /исход benefit harm   /сохранить   /выход')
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
                  f'action={brain["action"] or "-"} zone={brain["zone"] or "-"} '
                  f'prev_delta={delta} pruned={brain["pruned"]}')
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
    parser.add_argument('--chat',action='store_true')
    parser.add_argument('--state', type=Path)
    args = parser.parse_args()
    if args.chat:
        chat(args.state)
    else:
        parser.print_help()

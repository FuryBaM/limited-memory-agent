"""Scenario adapter only. No Russian command or raw text reaches the policy."""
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


def chat():
    sid,rng,core = 'A',Random(0),SocialCore()
    print('/кто A   /кто B   /сеанс   норма   манипуляция   качели   пауза   /выход')
    while True:
        try:
            cmd = input(f'{sid}> ').strip()
        except EOFError:
            break
        if cmd=='/выход':
            break
        if cmd.startswith('/кто ') and 0<len(cmd[5:].strip())<=128:
            sid = cmd[5:].strip()
            continue
        if cmd=='/сеанс':
            if sid in core.memory.speakers:
                print('[стенд] trust=%.3f' % core.new_session(sid))
            continue
        try:
            obs = packet(sid,cmd,rng)
        except ValueError:
            print('[стенд] Неизвестный сценарий')
            continue
        v,text = respond(core,obs)
        s = core.memory.speakers.get(sid)
        print(f'[стенд] {sid} trust={v.trust_level:.3f} mode={v.mode} intent={v.intent} '
              f'surprise_fast={s.fast_error if s else 0:.3f} '
              f'surprise_archive={s.archive_error if s else 0:.3f} '
              f'allow_speech={v.allow_speech} used={core.memory.used}')
        if text:
            print(text)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--chat',action='store_true')
    if parser.parse_args().chat:
        chat()
    else:
        parser.print_help()

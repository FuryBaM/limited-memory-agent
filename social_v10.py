"""V23 local chat and legacy V10 evaluation fixtures."""
from pathlib import Path
from dataclasses import replace
from mara import scale_brain
from mara.frames import ACTIONS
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


def grow_session(path, steps, seed, core=None):
    core = core or (SocialCore.load(path) if path.exists() else SocialCore(seed=seed))
    counts = grow_emergent(core, steps, seed)
    report = core.build_self_report()
    core.save(path)
    print(f'[мир] steps={steps} seed={seed} active={report.active_count}/{core.field.active_limit} '
          f'plastic={report.plastic_count}/{core.field.plastic_capacity} '
          f'energy={core.energy:.3f} selectivity_ratio={report.selectivity_ratio:.3f} '
          f'pruned={report.pruned_count} memory_peak={core.memory.peak}/200')
    for channel, actions in counts.items():
        visits = sum(actions.values())
        share = actions['engage'] / visits if visits else 0.
        print(f'{channel} engage={actions["engage"]}/{visits} ({share:.1%})')
    print(render_self_report(report))


def chat_line(core, sid, idle_sec, buffer):
    if not idle_sec:
        return input(f'{sid}> ')
    import os
    import select
    import sys
    fd = sys.stdin.fileno()
    print(f'{sid}> ', end='', flush=True)
    while b'\n' not in buffer:
        ready, _, _ = select.select([fd], [], [], idle_sec)
        if not ready:
            if not buffer and show_idle(core, core.tick_idle()):
                print(f'{sid}> ', end='', flush=True)
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            if not buffer:
                raise EOFError
            buffer.extend(b'\n')
        else:
            buffer.extend(chunk)
    end = buffer.index(b'\n')
    line = buffer[:end].decode(sys.stdin.encoding or 'utf-8', errors='replace')
    del buffer[:end+1]
    return line


def show_idle(core, event, manual=False):
    if event.target_id is None and not manual:
        return False
    delta = '-' if event.prev_delta is None else f'{event.prev_delta:+.2f}'
    print(f'\n[стенд] idle={core.idle.ticks} energy={core.energy:.3f} '
          f'stress={core.self_regulation.stress} pressure={core.idle.pressure:.2f} '
          f'cooldown={core.idle.cooldown} action={event.action} '
          f'target={event.target_id or "-"} prev_delta={delta}({event.delta_reason})')
    if event.text:
        print(f'Мара → {event.target_id}: {event.text}', flush=True)
    return True


def show_people(core):
    rows = {}
    for (sid, action), slot in core.speaker_tactics.slots.items():
        rows.setdefault(sid, []).append((action, slot))
    print(f'Тактики {len(core.speaker_tactics)}/{core.speaker_tactics.capacity}')
    for sid in sorted(rows, key=lambda k: -sum(s.heat for _, s in rows[k]))[:10]:
        ranked = sorted(rows[sid], key=lambda pair: -pair[1].expected_delta)
        for label, (action, s) in zip(('лучшее', 'худшее'), (ranked[0], ranked[-1])):
            print(f'  {sid} | {label} {action} expected_delta={s.expected_delta:+.3f} '
                  f'heat={s.heat:.2f} n={s.observations}')
            if len(ranked) == 1:
                break


def show_language(language):
    print(f'BrocaFrames {len(language)}/{language.capacity} '
          f'(active={language.active_count()}/{language.active_limit} plastic={language.plastic_count()} '
          f'ctx={language.ctx_filled()}/{language.ctx_cap} d_slot={language.d_slot})')
    print('Опоры:', ', '.join(f'{w} ({n})' for w,n in language.supports().most_common(12)) or '—')
    print('action | zone | frame | score | heat | uses | slot_obs | tightness')
    for action in ACTIONS:
        ranked = sorted(language.entries.values(),
                        key=lambda f: (f.zone == 'active', f.action_scores[action], f.heat, f.corpus_freq), reverse=True)
        for f in ranked[:3]:
            n_slots = f.pattern.count('[X]')
            if n_slots:
                obs_pair, tight_pair = language.slot_stats(f.frame_id)
                obs_s = ','.join(str(obs_pair[s]) for s in range(n_slots))
                tight_s = ','.join(f'{tight_pair[s]:.3f}' for s in range(n_slots))
            else:
                obs_s, tight_s = '-', '-'
            print(f"{action} | {f.zone} | {' '.join(f.pattern)}{f.punct} | {f.action_scores[action]:+.3f} "
                  f"| {f.heat:.2f} | {f.uses} | {obs_s} | {tight_s}")


def show_language_probe(language, word):
    rows = language.probe(word)
    if not rows:
        print(f'[стенд] Нет рамок со слотом [X] для пробы «{word}»')
        return
    print(f'Проба «{word}» ({len(rows)} рамок со слотом [X]):')
    def dump_rows(title, items):
        print(title)
        print('frame | fit | floor | pass | obs | tightness')
        for f, fit, fl, passed, obs, tight in items:
            print(f"{' '.join(f.pattern)}{f.punct} | {fit:+.3f} | {fl:+.3f} | "
                  f"{'OK' if passed else 'NO'} | {obs} | {tight:.3f}")
    dump_rows('Топ-5 наиболее совместимых:', rows[:5])
    if len(rows) > 5:
        dump_rows('Топ-5 наименее совместимых:', list(reversed(rows[-5:])))
    else:
        dump_rows('Наименее совместимые:', list(reversed(rows)))


def read_session(state, paths, core=None):
    if any(path.resolve() == state.resolve() for path in paths):
        raise ValueError('Файл состояния нельзя использовать как книгу')
    core = core or (SocialCore.load(state) if state.exists() else SocialCore())
    language = core.broca_frames
    for path in paths:
        with path.open(encoding='utf-8-sig') as stream:
            result = language.ingest_stream(stream)
        print(f'{path}  фраз={result.processed} принято={result.accepted} '
              f'вытеснено={result.pruned} рамок={result.retained}/{language.capacity}')
    core.save(state)
    show_language(language)


def show_synapses(layer, words):
    import math

    def row(buf, width, i):
        return buf[i*width:(i+1)*width]

    if not words:
        print('слово | gain | ||plastic|| | heat | obs')
        for word,i in sorted(layer.slots.items(),key=lambda x:-layer.heat.data[x[1]])[:15]:
            length = math.hypot(*row(layer.plastic.data,layer.d_plast,i))
            print(f'{word} | {layer.gain.data[i]:.4f} | {length:.4f} | '
                  f'{layer.heat.data[i]:.3f} | {layer.obs.data[i]}')
    elif len(words)==2 and all(word in layer.slots for word in words):
        def cosine(x,y):
            div = math.hypot(*x)*math.hypot(*y)
            return sum(a*b for a,b in zip(x,y))/div if div else 0.
        core = [row(layer.core,layer.d_core,layer.slots[w]) for w in words]
        full = [layer.forward(w).data[:] for w in words]
        print(f'cos(core)={cosine(*core):.6f}  cos(forward)={cosine(*full):.6f}')
    else:
        print('[стенд] /синапсы [два известных токена]')


def chat(state=None, adapter: InputAdapter | None = None, idle_sec=0., core=None, thought_bridge=None):
    buffer = bytearray()
    path = Path(state) if state else None
    core = core or (SocialCore.load(path) if path and path.exists() else SocialCore())
    adapter = adapter if adapter is not None else StructuralInputAdapter()
    bridge = None
    if thought_bridge is not None:
        from mara.thought_bridge import ThoughtBridge
        bridge = ThoughtBridge.load(thought_bridge)
    from mara.sleep import SleepReplayBuffer
    sleep_buf = SleepReplayBuffer(capacity=64)
    chat_history = []
    sid = 'A'
    print('/кто ID   /сеанс   /опыт   /слова   /синапсы   /речь   /я   /люди   /язык   /сон   /тишина [n]   /исход benefit harm   /сохранить   /выход')
    try:
        while True:
            cmd = chat_line(core, sid, idle_sec, buffer).strip()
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
            if cmd.split()[0] == '/синапсы':
                show_synapses(core.synaptic,cmd.lower().split()[1:])
                continue
            if cmd.split()[0] == '/язык':
                parts = cmd.split()
                if len(parts) == 1:
                    show_language(core.broca_frames)
                elif len(parts) == 3 and parts[1] == 'проба':
                    show_language_probe(core.broca_frames, parts[2].casefold())
                else:
                    print('[стенд] /язык [проба <слово>]')
                continue
            if cmd == '/люди':
                show_people(core)
                continue
            if cmd.split()[0] == '/тишина':
                try:
                    args = cmd.split()
                    n = int(args[1]) if len(args) > 1 else 1
                    if len(args) > 2 or n < 1:
                        raise ValueError
                except ValueError:
                    print('[стенд] /тишина [положительное целое число]')
                    continue
                for i in range(n):
                    show_idle(core, core.tick_idle(), manual=i == n-1)
                continue
            if cmd == '/я':
                reg = core.self_regulation
                trust = core.memory.speakers[sid].trust if sid in core.memory.speakers else .9
                association = core.field.assoc_band if sid in core.memory.speakers else 'neutral'
                ctx = reg.context(core.energy, trust, association)
                current = reg.effective(ctx)
                print(f'Саморегуляция {len(reg)}/{reg.capacity}  stress={reg.stress}  перестроек={reg.changes}')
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
            if cmd == '/сон':
                if bridge is not None:
                    from mara.sleep import sleep_consolidate
                    rep = sleep_consolidate(bridge, core, sleep_buf)
                    print(f'[сон] ran={rep.ran} rolled_back={rep.rolled_back} episodes={rep.episodes_used} '
                          f'val={rep.val_loss_before}->{rep.val_loss_after} reason={rep.reason}')
                else:
                    core.associative.decay(0.92)
                    core.synaptic.decay(0.95, 0.98)
                    sleep_buf.clear()
                    print(f'[сон] гомеостатический сброс (assoc={len(core.associative)}, energy={core.energy:.2f})')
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
                if bridge is not None:
                    from mara.thought import build_drive_thought_packet
                    v, text = bridge.respond_turn(core, sid, cmd, adapter, history=chat_history)
                    if v.allow_speech and text:
                        pkt = build_drive_thought_packet(core, sid, v)
                        p_scores = core.field.perception_scores or {}
                        sleep_buf.record(
                            cmd, text, pkt, decision=v,
                            prev_delta=v.prev_delta if v.prev_delta is not None else 0.0,
                            trust=pkt.trust,
                            coercion=float(p_scores.get('p_coercion', 0.0)),
                            pressure=float(p_scores.get('p_pressure', 0.0)),
                            history=chat_history,
                        )
                        chat_history.append((cmd, text))
                else:
                    v, text = respond(core, ObservationInput(sid, features=adapter.extract(cmd)))
            brain = core.field.diagnostics()
            delta = '-' if brain['prev_delta'] is None else f'{brain["prev_delta"]:+.2f}'
            meta = (f' fam={core.familiarity(sid):.2f} dw={core.metabolism.last.delta_w:.2f}'
                    if core.metabolism.enabled else '')
            print(f'[стенд] {sid} trust={v.trust_level:.3f} mode={v.mode} intent={v.intent} '
                  f'allow_speech={v.allow_speech} used={core.memory.used} '
                  f'active={brain["active"]}/{core.field.active_limit} plastic={brain["plastic"]}/{brain["plastic_capacity"]} '
                  f'energy={core.energy:.2f}{meta} assoc={brain["assoc_band"][:3]}({brain["assoc_score"]:+.2f}) '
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
    mode.add_argument('--read', type=Path, nargs='+', action='extend', help='Прочитать файлы UTF-8')
    mode.add_argument('--chat', action='store_true')
    mode.add_argument('--grow', type=int, metavar='N', help='Число шагов в мире')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--state', type=Path)
    parser.add_argument('--idle-sec', type=float, default=0., help='Интервал тишины в секундах, 0 отключает таймер')
    parser.add_argument('--backend', choices=('auto','py','cpp'), default='auto')
    parser.add_argument('--export-tensors', type=Path)
    parser.add_argument('--import-tensors', type=Path)
    parser.add_argument('--export-broca', type=Path, help='Экспортировать отдельный речевой адаптер Broca (LoRA)')
    parser.add_argument('--attach-broca', type=Path, help='Пристыковать отдельный речевой адаптер Broca (LoRA)')
    parser.add_argument('--thought-bridge', type=Path, help='Путь к папке ThoughtBridge (V27, требует torch/transformers)')
    parser.add_argument('--metabolic', action='store_true', help='Включить метаболизм энергии по |ΔW| и |W| (V34)')
    parser.add_argument('--scale', help='plastic=4096,self_reg=256,synaptic_v=2048,d_core=64,d_plast=16,tactics=128,broca=1024,broca_ctx=4096')
    args = parser.parse_args()
    if not 0 <= args.idle_sec < float('inf'):
        parser.error('--idle-sec требует конечное неотрицательное число')
    if not (args.read or args.chat or args.grow is not None or args.scale or args.export_tensors or args.import_tensors or args.export_broca or args.attach_broca):
        parser.print_help()
        parser.exit()
    if (args.read or args.grow is not None) and not args.state:
        parser.error('--read и --grow требуют --state')
    if (args.import_tensors or args.scale or args.attach_broca) and not (args.state or args.export_tensors or args.export_broca or args.chat):
        parser.error('Укажите --state, --export-tensors или --export-broca')
    if args.grow is not None and args.grow < 0:
        parser.error('Ожидается N >= 0')
    if args.export_tensors and args.state and args.export_tensors.resolve()==args.state.resolve():
        parser.error('Укажите отдельный файл для экспорта')
    if args.export_broca and args.state and args.export_broca.resolve()==args.state.resolve():
        parser.error('Укажите отдельный файл для экспорта Broca')
    if args.read and args.export_tensors and any(f.resolve()==args.export_tensors.resolve() for f in args.read):
        parser.error('Файл книги нельзя перезаписать весами')
    try:
        if args.import_tensors:
            core = SocialCore.import_tensors(args.import_tensors,backend=args.backend)
        elif args.state and args.state.exists():
            core = SocialCore.load(args.state,backend=args.backend)
        else:
            core = SocialCore(seed=args.seed,backend=args.backend)
        if args.metabolic:
            core.enable_metabolic_energy(True)
        if args.attach_broca:
            core.attach_broca(args.attach_broca)
        if args.scale:
            settings = {}
            for piece in args.scale.split(','):
                name,number = piece.split('=')
                name = name.strip()
                key = name if name in ('synaptic_v','d_core','d_plast') else name+'_cap'
                if key not in vars(type(core.scale)) or key in settings:
                    raise ValueError('Неизвестный или повторный параметр масштаба')
                settings[key] = int(number)
            scale_brain(core,replace(core.scale,**settings))
        if args.read:
            read_session(args.state,args.read,core)
        elif args.grow is not None:
            grow_session(args.state,args.grow,args.seed,core)
        elif args.chat:
            chat(args.state,idle_sec=args.idle_sec,core=core,thought_bridge=args.thought_bridge)
        elif args.state and (args.import_tensors or args.attach_broca or args.scale and not (args.export_tensors or args.export_broca)):
            core.save(args.state)
        if args.export_tensors:
            core.export_tensors(args.export_tensors)
        if args.export_broca:
            core.export_broca(args.export_broca)
        if args.scale or args.import_tensors or args.export_tensors or args.export_broca or args.attach_broca:
            print(f'[стенд] backend={core.backend.name} {core.scale}')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

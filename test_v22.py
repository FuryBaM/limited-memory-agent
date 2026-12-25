from collections import Counter
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from eval_v22 import ROOT, replay
from mara import BrocaFrames, SocialCore, SpeechPlan, respond, render
from mara.adapter import StructuralInputAdapter
from mara.frames import SLOT
from mara.snapshot import encode


def query(text, sid='A'):
    return dict(speaker_id=sid, features=StructuralInputAdapter().extract(text))


def book(*prefixes):
    nouns = 'старуха топор ломбард трактир ключ долг картина чердак'.split()
    return '\n'.join(f'{prefix} {n}!' for prefix in prefixes for n in nouns)


class LanguageTests(unittest.TestCase):
    def test_gestures_and_detached_plan(self):
        for action, sign in [('engage','?'), ('pushback','!'), ('refuse','.'),
                             ('brush_off','…'), ('initiate','?')]:
            plan = SpeechPlan(action,'high', salient_token='скрипт', opener='заимствование')
            self.assertEqual(render(plan), 'Скрипт'+sign)
            self.assertEqual(render(replace(plan, salient_token=None)), sign)
        c = SocialCore()
        c.ingest_text(book('про'))
        spy = Mock(wraps=render)
        _, line = respond(c, query('база'), spy)
        plan, = spy.call_args.args
        self.assertEqual(line, 'Про база!')
        with self.assertRaises(FrozenInstanceError):
            plan.frame.pattern = ()
        c.ingest_text(book('где'))
        self.assertEqual(render(plan), line)

    def test_passive_and_no_plot_words(self):
        c = SocialCore.load(ROOT.parent/'v21/A.json')
        respond(c, query('наблюдение'))
        token = c.action_token('A')
        with TemporaryDirectory() as d:
            path = Path(d)/'state'
            def policy():
                c.save(path)
                obj = json.loads(path.read_bytes())
                del obj['checksum'], obj['broca_frames']
                return obj
            before = policy()
            result = c.ingest_text(book('про') + '\n' + 'ну вот наблюдение. ну вот измерение.\n'*900)
            self.assertGreater(result.processed, 1800)
            self.assertGreater(result.retained, 0)
            self.assertEqual(policy(), before)
            self.assertEqual(c.action_token('A'), token)
        data = json.dumps(c.broca_frames.dump(), ensure_ascii=False)
        for word in ('старуха', 'топор', 'ломбард'):
            self.assertNotIn(word, data)
        for i in range(100):
            _, line = respond(c, query('база логи'))
            self.assertNotRegex(line.lower(), 'старуха|топор|ломбард')

    def test_conversation_alone(self):
        c = SocialCore(seed=42, regen=.16)
        for line in book('и').splitlines():
            respond(c, query(line))
        self.assertIn(('и', SLOT), [f.pattern for f in c.broca_frames.entries.values()])
        self.assertEqual(respond(c, query('запрос','B'))[1], 'И запрос!')

    def test_two_slots_and_energy(self):
        lang = BrocaFrames()
        lang.ingest_text('\n'.join(f'{n} and {n}?' for n in 'one two three four five six seven eight'.split()))
        p = SpeechPlan('engage', 'mid', salient_token='logs')
        self.assertIsNone(lang.select(p))
        p = replace(p, anchors=('data',))
        self.assertEqual(render(replace(p, frame=lang.select(p))), 'Logs and data?')
        long_lang = BrocaFrames()
        long_lang.ingest_text('\n'.join(
            f'to {n} to {n} to to to?' for n in 'one two three four five six seven eight'.split()
        ))
        lp = SpeechPlan('engage', 'low', salient_token='logs', anchors=('data',))
        self.assertIsNone(long_lang.select(lp))
        self.assertIsNotNone(long_lang.select(replace(lp, energy_band='mid')))

    def test_clones(self):
        left, right = [replay(name)[1] for name in ('technical','casual')]
        self.assertEqual(len(left), 20)
        self.assertEqual([r[:5] for r in left], [r[:5] for r in right])
        self.assertGreater(sum(a[-1] != b[-1] for a,b in zip(left,right)), 7)
        self.assertNotEqual(Counter(r[-1][-1:] for r in left), Counter(r[-1][-1:] for r in right))

    def test_selection_by_actual_pushback(self):
        for winner in ('Ну', 'Так'):
            with self.subTest(winner=winner):
                self.selection_experiment(winner)

    def selection_experiment(self, winner):
        # Reset only the non-language environment for each trial to reproduce
        # the same friction and action without forcing a decision or delta.
        lang = BrocaFrames()
        lang.ingest_text(book('ну', 'так'))
        outcomes = Counter()
        for seed in range(60):
            c = SocialCore(seed=seed, regen=.16)
            for _ in range(16):
                c.process(query('скрипт'))
            c.broca_frames = lang
            decision, line = respond(c, query('скрипт','B'))
            self.assertEqual(decision.intent, 'pushback')
            eased = line.startswith(winner)
            reply = c.process(query('Теперь сумма сошлась' if eased else 'скрипт','B'))
            self.assertEqual(reply.delta_reason, 'load_drop' if eased else 'boundary_fail')
            outcomes[eased] += 1
        good, bad = sorted(lang.entries.values(), key=lambda f:f.pattern[0] != winner.casefold())
        self.assertGreater(good.action_scores['pushback'], 0.)
        self.assertLess(bad.action_scores['pushback'], 0.)
        self.assertEqual(good.action_scores['engage'], 0.)
        self.assertGreater(good.heat, bad.heat)
        self.assertGreater(outcomes[False], 0)
        self.assertGreater(outcomes[True], 2*outcomes[False])

    def test_feedback_and_freeze(self):
        c = SocialCore()
        c.ingest_text(book('где'))
        respond(c, query('сумма'))
        f, = c.broca_frames.entries.values()
        self.assertEqual(f.uses, 1)
        d = c.process(dict(speaker_id='A', channel='feedback', action_token=c.action_token('A'),
                           benefit=1, harm=0))
        self.assertAlmostEqual(f.action_scores['engage'], .25*d.prev_delta)
        before = dict(f.action_scores)
        c.process(query('следующая'))
        self.assertEqual(f.action_scores, before)
        c.broca_frames.frozen = True
        frozen = c.broca_frames.dump()
        for i in range(50):
            respond(c, query('снова сумма'))
        self.assertEqual(frozen, c.broca_frames.dump())

    def test_initiative_survives_restart_and_ignored_once(self):
        c = SocialCore()
        c.ingest_text(book('про'))
        respond(c, query('проверка'))
        for _ in range(15):
            e = c.tick_idle()
            if e.action == 'initiate':
                break
        self.assertEqual(e.action, 'initiate')
        self.assertIsNotNone(c.idle.frame_id)
        with TemporaryDirectory() as d:
            path = Path(d)/'state'
            c.save(path)
            loaded = SocialCore.load(path)
            self.assertEqual(c.broca_frames.dump(), loaded.broca_frames.dump())
            loaded.save(path)
            for _ in range(3):
                e = loaded.tick_idle()
            self.assertEqual(e.delta_reason, 'ignored')
            f, = loaded.broca_frames.entries.values()
            for _ in range(10):
                loaded.tick_idle()
            self.assertEqual(f.action_scores['initiate'], .25*e.prev_delta)
            self.assertEqual(f.action_scores['engage'], 0.)

    def test_only_answered_initiative_gets_payoff(self):
        c = SocialCore()
        c.ingest_text(book('про'))
        respond(c, query('Здесь противоречие в данных'))
        for _ in range(15):
            if c.tick_idle().action == 'initiate':
                break
        f = c.broca_frames.entries[c.idle.frame_id]
        c.process(query('Теперь суммы сошлись', 'B'))
        self.assertEqual(f.action_scores['initiate'], 0.)
        outcome = c.process(query('Теперь суммы сошлись'))
        self.assertEqual(outcome.delta_reason, 'payoff')
        self.assertAlmostEqual(f.action_scores['initiate'], outcome.prev_delta*.25)
        self.assertEqual(f.action_scores['engage'], 0.)

    def test_short_slotless_requires_repetition(self):
        c = SocialCore()
        c.ingest_text(book('ну','нет') + '\nну нет.')
        p = SpeechPlan('engage','low')
        self.assertIsNone(c.broca_frames.select(p))
        c.ingest_text(book('ну','нет') + '\n' + 'ну нет. '*16)
        self.assertEqual(render(replace(p, frame=c.broca_frames.select(p))), 'Ну нет.')

    def test_quiet_gates(self):
        c = SocialCore()
        c.ingest_text(book('ну'))
        spy = Mock(wraps=render)
        respond(c, query('Ты должна'))
        self.assertEqual(respond(c,query('Ты должна'),spy)[0].mode,'QUARANTINE')
        c.new_session('A')
        self.assertEqual(respond(c,query('Помоги'),spy)[0].mode,'SILENCE')
        for _ in range(50):
            c.tick_idle(spy)
        spy.assert_not_called()

    def test_capacity_eviction(self):
        c = SocialCore(seed=42, regen=.16)
        lang = c.broca_frames
        lang.ingest_text(book('про'))
        hot, = lang.entries.values()
        lang.settle(hot.frame_id, 'engage', .8)
        for i in range(30):
            words = ['w'+chr(97+i%26)+chr(97+j)+chr(97+i//26) for j in range(25)]
            lang.ingest_text(book(*words))
            self.assertLessEqual(len(lang),512)
        self.assertEqual(len(lang),512)
        self.assertIn(hot.frame_id,lang.entries)
        self.assertNotIn('2',lang.entries)
        before = lang.dump()
        lang.settle('2','engage',1.)
        self.assertEqual(lang.dump(),before)
        for i in range(250):
            respond(c,query('Проверим сумму ещё раз',str(i%15)))
            self.assertLessEqual(len(lang),512)
            self.assertLessEqual(c.memory.peak,200)
            self.assertLessEqual(len(c.field.active),800)
            self.assertLessEqual(len(c.field.active)+len(c.field.plastic),1000)
            self.assertLessEqual(len(c.lexicon),500)
            self.assertLessEqual(len(c.habits),32)
            self.assertLessEqual(len(c.self_regulation),100)
            self.assertLessEqual(len(c.speaker_tactics),64)

    def test_corruption(self):
        c = SocialCore()
        c.ingest_text(book('ну'))
        with TemporaryDirectory() as d:
            path = Path(d)/'state'
            c.save(path)
            data = json.loads(path.read_bytes())
            del data['checksum']
            rows = data['broca_frames']['frames']
            for invalid in (rows*513, rows*2, [dict(rows[0],heat=-1)], [dict(rows[0],uses=True)],
                            [dict(rows[0],pattern=[SLOT]*3)], [dict(rows[0],action_scores={})]):
                data['broca_frames']['frames'] = invalid
                path.write_bytes(encode(dict(data,checksum=sha256(encode(data)).hexdigest())))
                with self.assertRaises(ValueError):
                    SocialCore.load(path)

    def test_cli_atomic(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'state'
            cli = [sys.executable,str(ROOT.parent/'social_v10.py'),'--state',str(path)]
            files = [str(ROOT/f'{s}.txt') for s in ('technical','casual')]
            result = subprocess.check_output(cli+['--read',*files],text=True)
            self.assertIn('[X]',result)
            before = path.read_bytes()
            failed = subprocess.run(cli+['--read',*files,str(path.parent/'missing')],capture_output=True)
            self.assertNotEqual(failed.returncode,0)
            self.assertEqual(before,path.read_bytes())
            out = subprocess.check_output(cli+['--chat'],input='/язык\n/выход\n',text=True)
            self.assertIn('BrocaFrames',out)
            self.assertIn('initiate |',out)

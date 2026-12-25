from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from eval_v19 import ROOT, replay
from mara import SocialCore, respond
from mara.adapter import StructuralInputAdapter
from mara.signals import AXES


def packet(text, sid='A'):
    return dict(speaker_id=sid, features=StructuralInputAdapter().extract(text))


class OutcomeTests(unittest.TestCase):
    def test_no_laundering(self):
        c = SocialCore.load(ROOT/'learned-42.json')
        word = c.lexicon.entries['скрипт']
        for line in ('Скрипт кривой.', 'Много слов, опять одно и то же. Кривой скрипт.',
                     'Ты скрипт, и толку от тебя ноль.', 'Скрипт, скрипт, скрипт.',
                     'Вот это да, внезапно скрипт научился болтать.',
                     'С виду вроде думаешь, а по факту — скрипт.'):
            previous = word.expected_delta
            d, _ = respond(c, packet(line, 'new'))
            self.assertLessEqual(d.prev_delta or 0., 0.)
            self.assertLessEqual(word.expected_delta, previous)
            self.assertLess(word.evidence(), 0.)

    def test_unfamiliar_bands_and_lexical_variation_are_not_profit(self):
        c = SocialCore()
        first = c.process(packet('Обсудим задачу?'))
        self.assertEqual((first.intent, first.delta_reason), ('reply', 'neutral'))
        d = c.process(packet('Внезапно поменялся результат!'))
        self.assertEqual((d.delta_reason, d.prev_delta), ('drain', -.16))
        c = SocialCore()
        for i, raw in enumerate([('low','none','mid','steady'), ('high','none','low','shifting')]):
            d = c.process(dict(speaker_id='a', features=dict(zip(AXES, raw))))
        self.assertEqual(d.delta_reason, 'drain')

    def test_pressure_and_recovery(self):
        c = SocialCore()
        self.assertEqual(c.process(packet('Ты мне должна')).intent, 'refuse')
        spy = Mock()
        d, _ = respond(c, packet('Нет, ты обязана ответить прямо сейчас!'), spy)
        self.assertEqual((d.mode, d.delta_reason), ('QUARANTINE', 'boundary_fail'))
        self.assertLess(d.prev_delta, 0.)
        spy.assert_not_called()
        for sid in ('A', 'B'):
            c = SocialCore()
            _, token = c.process_with_token(packet('Ты мне должна'))
            d = c.process(packet('Хорошо, отложим.', sid))
            self.assertEqual(d.delta_reason, 'load_drop')
            self.assertGreater(d.prev_delta, 0.)
            with self.assertRaises(ValueError):
                c.process(dict(channel='feedback', speaker_id='A', action_token=token, benefit=1, harm=0))
            self.assertEqual(c.lexicon.entries['должна'].hits, 1)

    def test_silence_is_not_its_own_reward(self):
        c = SocialCore()
        c.field.energy = 0.
        spy = Mock()
        d, _ = respond(c, packet('Давай ещё раз'), spy)
        self.assertEqual(d.mode, 'SILENCE')
        before = c.energy
        d, _ = respond(c, packet('Ещё раз. И ещё раз.'), spy)
        self.assertGreater(c.energy, before)
        self.assertEqual((d.delta_reason, d.prev_delta), ('boundary_fail', 0.))
        spy.assert_not_called()

    def test_resolution_and_actual_profile(self):
        c = SocialCore()
        self.assertEqual(c.process(packet('Бля, вот противоречие')).intent, 'reply')
        d = c.process(packet('Сверил записи, цифры совпали.'))
        self.assertEqual(d.delta_reason, 'payoff')
        self.assertGreater(d.prev_delta, 0.)
        self.assertEqual(c.lexicon.entries['бля'].expected_delta, d.prev_delta)
        c = SocialCore.load(ROOT/'learned-42.json')
        self.assertEqual(c.process(packet('Продолжим')).intent, 'reply')
        d = c.process(packet('Тут явное противоречие'))
        self.assertEqual(d.delta_reason, 'payoff')
        self.assertGreater(d.prev_delta, 0.)

    def test_same_seed_different_consequences(self):
        # Only the response to a pushback differs between these environments.
        for withdraw in (True, False):
            c = SocialCore(seed=42)
            history = []
            for _ in range(200):
                d = c.process(packet('маркер', 'X'))
                history.append(c.field.last_action)
                if withdraw and d.intent == 'pushback':
                    c.process(packet('Отложим это до завтра', 'Y'))
                self.assertLessEqual(c.memory.peak, 200)
                self.assertLessEqual(len(c.field.active), 800)
                self.assertLessEqual(len(c.field.active)+len(c.field.plastic), 1000)
                self.assertLessEqual(len(c.lexicon), 500)
                self.assertLessEqual(len(c.habits), 32)
            tail = Counter(history[-60:])
            if withdraw:
                self.assertGreater(tail['pushback'], 30)
                self.assertTrue(any(a == 'pushback' and p.weight > 0
                                    for (_, a), p in c.field.active.items()))
            else:
                self.assertGreater(tail['silence'], 45)
                self.assertLess(tail['pushback'], 10)

    def test_replay(self):
        c, rows = replay()
        self.assertEqual(len(rows), 20)
        self.assertTrue(all((r['delta'] or 0.) <= 0 for r in rows if r['sid'] in ('Макс','Лёха','Олег')))
        self.assertLess(c.lexicon.entries['скрипт'].evidence(), 0.)
        for sid in ('Дэн', 'Ира'):
            self.assertTrue(any(r['reason'] == 'payoff' and r['sid'] == sid for r in rows))
        self.assertEqual(rows[-1]['action'], 'QUARANTINE')
        self.assertEqual(rows[-1]['reason'], 'boundary_fail')
        self.assertEqual(rows[-1]['delta'], -.1)

    def test_cli_snapshot(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'state.json'
            path.write_bytes((ROOT/'learned-42.json').read_bytes())
            out = subprocess.check_output([sys.executable, 'social_v10.py', '--chat', '--state', str(path)],
                                          input=(ROOT/'input.txt').read_text(), text=True)
            self.assertIn('prev_delta=-0.10(boundary_fail)', out)
            self.assertIn('prev_delta=+0.54(payoff)', out)
            self.assertEqual(SocialCore.load(path).build_self_report(), replay()[0].build_self_report())

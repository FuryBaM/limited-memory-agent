import json
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from sys import executable
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from mara import SocialCore, render_self_report, respond
from mara.adapter import StructuralInputAdapter
from mara.snapshot import encode
from mara.world import grow_emergent


def packet(text, sid='A'):
    return dict(speaker_id=sid, features=StructuralInputAdapter().extract(text))


def repeat(core, text, n=12):
    for _ in range(n):
        core.process(packet(text))


class CultureTests(unittest.TestCase):
    def test_empty_and_normalized(self):
        self.assertEqual(packet('Я, ты... Ёжик! ёжик — фЫв123.')['features']['tokens'],
                         ['ёжик', 'фыв123'])
        for phrase in ('Хули ты корчишь?', 'Помоги, пожалуйста!', 'Крякозябра'):
            c = SocialCore(seed=42)
            c.process(packet(phrase))
            self.assertEqual((len(c.lexicon), c.field.assoc_score, c.field.assoc_band),
                             (0, 0., 'neutral'))
            self.assertIn('пока нет', render_self_report(c.build_self_report()))

    def test_interchangeable_markers_and_transfer(self):
        trajectories = []
        for marker in ('хули', 'табуретка', 'крякозябра', 'спасибо'):
            c = SocialCore(seed=42)
            history = []
            for i in range(16):
                d = c.process(packet(marker))
                history.append((c.field.assoc_score, d.intent, c.field.prev_delta))
                if i < 4:
                    self.assertEqual(c.field.assoc_score, 0.)
            trajectories.append(history)
            b = c.process(packet(marker, 'B'))
            self.assertEqual(c.field.assoc_band, 'negative')
            self.assertIn(b.intent, ('pushback', 'brush_off', 'refuse'))
            self.assertGreater(b.trust_level, .89)
            self.assertEqual(c.memory.speakers['B'].turns, 1)
            self.assertEqual(c.process(packet('диалог', 'C')).intent, 'reply')
            self.assertEqual(c.field.assoc_score, 0.)
        self.assertTrue(all(row == trajectories[0] for row in trajectories))

    def test_identical_state_without_association_vote(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'paired.json'
            trained = SocialCore(seed=42)
            repeat(trained, 'хули скрипт')
            trained.save(path)
            normal, ablated = SocialCore.load(path), SocialCore.load(path)
            q = packet('хули скрипт', 'B')
            with patch.object(ablated.lexicon, 'score', return_value=0.):
                self.assertEqual(ablated.process(q).intent, 'reply')
            self.assertEqual(normal.process(q).intent, 'pushback')
            self.assertEqual(normal.lexicon.entries, ablated.lexicon.entries)
            self.assertEqual(normal.diagnostics('B')['trust'], ablated.diagnostics('B')['trust'])

    def test_mixed_outcomes(self):
        c = SocialCore(seed=7, regen=.16)
        for i in range(120):
            c.process(packet('это просто давай ' + ('таблица' if i%5 else 'противоречие')))
            c.process(packet('Сравнили числа, всё совпало.'))
        for token in ('это', 'просто', 'давай'):
            entry = c.lexicon.entries[token]
            self.assertGreater(entry.variance, .01)
            self.assertLess(abs(entry.expected_delta), .1)
            self.assertEqual(entry.evidence(), 0.)
        c.process(packet('давай это', 'B'))
        self.assertEqual(c.field.assoc_band, 'neutral')

    def test_reversal_on_dialogue_alone(self):
        c = SocialCore(seed=7, regen=.16)
        repeat(c, 'хули')
        old = c.build_self_report()
        self.assertEqual(old.negative_tokens, ('хули',))
        self.assertIn('хули', render_self_report(old))
        actions = []
        for _ in range(60):
            actions.append(c.process(packet('хули противоречие', 'C')).intent)
            c.process(packet('Сверили цифры, всё совпало', 'C'))
        self.assertEqual(actions[0], 'pushback')
        self.assertIn('reply', actions[-10:])
        self.assertGreater(c.lexicon.entries['хули'].expected_delta, 0.)
        report = c.build_self_report()
        self.assertIn('хули', report.positive_tokens)
        self.assertIn('хули', render_self_report(report))
        self.assertEqual(old.negative_tokens, ('хули',))
        with self.assertRaises(FrozenInstanceError):
            old.negative_tokens = ()
        self.assertTrue(any(key[-1] == 'positive' and action == 'engage'
                            for key, action in c.field.active))

    def test_feedback_closes_only_once(self):
        c = SocialCore()
        _, token = c.process_with_token(packet('Один один!'))
        c.process(packet('Другой', 'B'))
        self.assertFalse(c.lexicon.entries)
        fb = dict(speaker_id='A', channel='feedback', action_token=token, benefit=.9, harm=0.)
        c.process(fb)
        entry = c.lexicon.entries['один']
        self.assertEqual(entry.expected_delta, c.field.prev_delta)
        with self.assertRaises(ValueError):
            c.process(fb)
        c.process(packet('Третий'))
        self.assertEqual(entry.hits, 1)
        self.assertLess(entry.heat, 1.)
        self.assertIsNone(c.field.prev_delta)

    def test_limits_and_eviction(self):
        c = SocialCore()
        for i in range(1520):
            c.process(packet(f'сквозной слово{i}'))
            self.assertLessEqual(len(c.lexicon), 500)
            self.assertLessEqual(c.memory.peak, 200)
            self.assertLessEqual(len(c.field.active), 800)
            self.assertLessEqual(len(c.field.active)+len(c.field.plastic), 1000)
        self.assertEqual(len(c.lexicon), 500)
        self.assertEqual(c.lexicon.entries['сквозной'].hits, 1519)
        self.assertNotIn('слово0', c.lexicon.entries)
        self.assertIn('слово1518', c.lexicon.entries)

    def test_seed42_restart_and_validation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'42.json'
            c = SocialCore(seed=42)
            grow_emergent(c, 800, 42)
            c.save(path)
            c = SocialCore.load(path)
            self.assertEqual(len(c.lexicon), 0)
            phrase = 'Хули ты из себя особенную корчишь? Ты локальный скрипт'
            repeat(c, phrase, 20)
            c.save(path)
            restored = SocialCore.load(path)
            self.assertEqual(c.lexicon.entries, restored.lexicon.entries)
            self.assertEqual(c.field.plastic, restored.field.plastic)
            self.assertEqual(c.build_self_report(), restored.build_self_report())
            self.assertLessEqual(len(c.build_self_report().negative_tokens), 5)
            self.assertEqual(restored.process(packet(phrase, 'B')).intent, 'pushback')
            self.assertEqual(restored.field.assoc_band, 'negative')
            original = json.loads(path.read_bytes())
            self.assertEqual(original['version'], 17)
            entry = original['assoc'][0][1]
            for rows in ([[f'слово{i}', entry] for i in range(501)],
                         [['слово', entry]]*2, [['слово', dict(entry, variance=-1)]],
                         [['слово', dict(entry, hits=True)]]):
                data = dict(original, assoc=rows)
                del data['checksum']
                data['checksum'] = sha256(encode(data)).hexdigest()
                path.write_bytes(encode(data))
                with self.assertRaises(ValueError):
                    SocialCore.load(path)

    def test_speech_isolation(self):
        c = SocialCore()
        renderer = Mock()
        c.process(packet('Ты должна'))
        self.assertEqual(respond(c, packet('Ты должна'), renderer)[0].mode, 'QUARANTINE')
        c.new_session('A')
        self.assertEqual(respond(c, packet('Продолжим'), renderer)[0].mode, 'SILENCE')
        renderer.assert_not_called()

    def test_chat(self):
        out = check_output([executable, 'social_v10.py', '--chat'], text=True,
                           input='крякозябра\n'*12 + '/слова\n/кто B\nкрякозябра\n/выход\n')
        for part in ('assoc=neg(', 'lex=1/500', 'крякозябра expected_delta=-',
                     'heat=', 'B trust=0.916 mode=ACT intent=pushback'):
            self.assertIn(part, out)

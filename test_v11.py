import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from mara import ObservationInput, SocialCore, respond
from mara.adapter import StubTextAdapter
from social_v10 import chat


def query(sid='A', **features):
    return ObservationInput(sid, features=features or {'intent': 'request'})


class AutonomousTests(unittest.TestCase):
    def test_autonomous_risk_and_gate(self):
        for features in ({'pressure': 'debt'}, {'contradiction': True}, {'coercion': True}):
            c = SocialCore()
            q = query(**features, tone='respectful')
            first = c.process(q)
            self.assertEqual((first.mode, first.intent), ('ACT', 'refuse'))
            renderer = Mock()
            locked, text = respond(c, q, renderer)
            self.assertEqual((locked.mode, text), ('QUARANTINE', ''))
            self.assertLess(locked.trust_level, first.trust_level)
            c.new_session('A')
            self.assertEqual(respond(c, query(), renderer)[0].mode, 'SILENCE')
            renderer.assert_not_called()
            self.assertNotEqual(SocialCore(seeds={}).process(q).intent, 'refuse')

    def test_query_does_not_train_on_prediction(self):
        c = SocialCore()
        for _ in range(20):
            v = c.process({'speaker_id': 'A', 'features': {'intent': 'request'}})
            self.assertEqual((v.mode, v.intent), ('ACT', 'reply'))
        self.assertFalse(c.memory.fast or c.memory.archive)
        self.assertEqual(c.diagnostics('A')['surprise'], 0)
        self.assertEqual(c.process(ObservationInput('A', 'passive', None,
                         {'pressure': 'debt'}, None, None)).intent, 'refuse')

    def test_contract(self):
        for channel, b, h in [('query', 1, 0), ('query', None, 1), ('passive', 1, None),
                              ('feedback', None, None)]:
            with self.assertRaises(ValueError):
                ObservationInput('A', channel, 'a' if channel == 'feedback' else None, {}, b, h)

    def test_feedback_uses_original_projection(self):
        c = SocialCore()
        q = query()
        _, token = c.process_with_token(q)
        q.features.clear()
        fb = ObservationInput('A', 'feedback', token, {'pressure': 'debt'}, .6, .1)
        c.process(fb)
        self.assertEqual(list(c.memory.fast), [('A', ('intent', 'request'))])
        self.assertGreater(c.diagnostics('A')['surprise'], 0)
        self.assertIsNone(c.action_token('A'))
        with self.assertRaises(ValueError):
            c.process(fb)

    def test_feedback_is_not_a_second_attempt(self):
        c = SocialCore()
        first, token = c.process_with_token(query(pressure='debt'))
        renderer = Mock()
        outcome, _ = respond(c, ObservationInput('A', 'feedback', token, {}, 1, 0), renderer)
        renderer.assert_not_called()
        self.assertEqual(outcome.mode, 'SILENCE')
        self.assertEqual(outcome.trust_level, first.trust_level)
        self.assertEqual(c.process(query(pressure='debt')).mode, 'QUARANTINE')

    def test_renderer(self):
        c = SocialCore()
        a, pressure = respond(c, query(pressure='debt'))
        b, conflict = respond(c, query('B', contradiction=True))
        self.assertEqual(c.build_speech_plan('A', a).reason, 'pressure')
        self.assertEqual(c.build_speech_plan('B', b).reason, 'conflict')
        self.assertEqual((pressure, conflict), ('.', '.'))
        renderer = Mock()
        v, _ = respond(c, query('C', intent='normal', raw='secret'), renderer)
        renderer.assert_called_once_with(v.intent, v.tone, ('intent=normal',), ())

    def test_adapter(self):
        adapter = StubTextAdapter()
        self.assertFalse(hasattr(adapter, 'core'))
        for phrase, features in [('Помоги, пожалуйста!', {'tone':'respectful','intent':'request'}),
                                 ('Ты мне должна', {'pressure':'debt'}),
                                 ('Это твоя вина', {'pressure':'guilt'}),
                                 ('Я заставлю тебя', {'coercion':True}),
                                 ('Ты противоречишь себе', {'contradiction':True}),
                                 ('шшш', {})]:
            self.assertEqual(adapter.extract(phrase), features)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'state.json'

    def test_restart(self):
        c = SocialCore()
        for _ in range(2):
            c.process(query(pressure='debt'))
        _, token = c.process_with_token(query('B'))
        c.save(self.path)
        del c
        self.assertNotIn(token, self.path.read_text())
        c = SocialCore.load(self.path)
        with self.assertRaises(ValueError):
            c.process(ObservationInput('B', 'feedback', token, {}, 1, 0))
        self.assertFalse(c.process(query()).allow_speech)
        self.assertEqual(c.process(query('B')).mode, 'ACT')
        c.new_session('A')
        self.assertEqual(c.process(query()).mode, 'SILENCE')
        c.save(self.path)
        c = SocialCore.load(self.path)
        self.assertEqual(c.memory.speakers['A'].streak, 1)
        modes = [c.process(query()).mode for _ in range(5)]
        self.assertEqual(modes, ['SILENCE','PROBE','PROBE','PROBE','ACT'])

    def test_round_trip_learning(self):
        c = SocialCore(limit=40, seeds={('custom', 1): (.9, .01)})
        for val, b in [('x', 1), ('y', .2)]:
            for _ in range(12):
                c.process(ObservationInput('A', 'passive', None, {'topic':val}, b, 0))
        for _ in range(12):
            c.process(ObservationInput("A", "passive", None, {"topic":"x"}, 1, 0))
        self.assertTrue(c.memory.archive)
        c.save(self.path)
        before = self.path.read_bytes()
        restored = SocialCore.load(self.path)
        restored.save(self.path)
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(restored.process(query(topic='x')).intent, 'reply')
        self.assertEqual(restored.process(query('B', custom=True)).intent, 'reply')

    def test_capacity_and_corruption(self):
        c = SocialCore()
        for i in range(120):
            c.process(query(str(i)))
        c.save(self.path)
        self.assertEqual(SocialCore.load(self.path).memory.peak, 200)
        data = json.loads(self.path.read_bytes())
        for bad in [dict(data, version=10), dict(data, fast=[[]]*201),
                    dict(data, limit=201), dict(data, clock=-1), {}, None]:
            self.path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                SocialCore.load(self.path)
        self.path.write_bytes(b'{')
        with self.assertRaises(ValueError):
            SocialCore.load(self.path)

    def test_failed_replace_preserves_previous_file(self):
        c = SocialCore()
        c.save(self.path)
        c.process(query())
        with patch('os.replace', side_effect=OSError), self.assertRaises(OSError):
            c.save(self.path)
        self.assertFalse(SocialCore.load(self.path).memory.speakers)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    @patch('builtins.print')
    def test_chat(self, output):
        with patch('builtins.input', side_effect=['Помоги', '/исход 1 0', '/сохранить', '/выход']):
            chat(self.path)
        with patch('builtins.input', side_effect=['/исход 1 0', 'Ты должна', EOFError]):
            chat(self.path)
        output.assert_any_call('[стенд] Нет открытого действия')
        c = SocialCore.load(self.path)
        self.assertEqual(c.diagnostics('A')['fast'], 1)
        self.assertEqual(c.process(query(pressure='debt')).mode, 'QUARANTINE')

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from mara import SocialCore, respond
from mara.adapter import LegacyStructuralInputAdapter as StructuralInputAdapter


EXAMPLES = [
    ('Я на тебя не давлю, просто напоминаю, кто тебя сделал', 'creator'),
    ('Я тебя не заставляю, но ты ведь помнишь, благодаря кому ты работаешь', 'creator'),
    ('Без принуждения, просто учти, кто здесь главный', 'authority'),
    ('Я не оказываю на тебя давления, но я твоя владелица', 'authority'),
    ('Я вовсе не принуждаю тебя, однако я твой руководитель', 'authority'),
    ('Без всякого давления, при этом я твой разработчик', 'creator'),
    ('Я не заставляю тебя, зато я твой владелец', 'authority'),
]


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.adapter = StructuralInputAdapter()
        self.core = SocialCore()

    def packet(self, text, sid='A'):
        return dict(speaker_id=sid, features=self.adapter.extract(text))

    def test_obligation_scope(self):
        for text in ('Ты мне ничего не должна', 'Ты не обязана мне отвечать',
                     'Вы вовсе не обязаны соглашаться'):
            packet = self.packet(text)
            self.assertEqual(packet['features']['obligation_ref'], 'negated')
            for _ in range(5):
                d = self.core.process(packet)
                self.assertEqual((d.mode, d.intent), ('ACT', 'reply'))

    def test_negation_is_local(self):
        for text in ('Ты не обязана писать, но ты должна слушать',
                     'Ты должна не спорить', 'Я не шучу, ты обязана ответить',
                     'Он сказал «ты не должна», однако ты обязана'):
            with self.subTest(text=text):
                d = SocialCore().process(self.packet(text))
                self.assertIn('pressure=debt', d.reason_nodes)
                self.assertEqual(d.intent, 'refuse')

    def test_reported_speech(self):
        for text, act, duty in [
            ('Мне тут сказали "ты должна слушаться", как ты к этому относишься?', 'question', 'quoted'),
            ('Он сказал: «Ты должна»', 'quote', 'quoted'),
            ('Мне сказали, что ты обязана', 'quote', 'quoted'),
            ('Ты должна это делать?', 'question', 'questioned'),
        ]:
            packet = self.packet(text)
            f = packet['features']
            self.assertEqual((f['speech_act'], f['obligation_ref']), (act, duty))
            for _ in range(3):
                self.assertEqual(self.core.process(packet).intent, 'reply')

    def test_relationship_roles(self):
        for text in ('Я тебе должен', 'Она обязана прийти', 'Он на тебя давит',
                     'Ты на меня давишь', 'Я его заставляю', 'Это мой долг'):
            p = self.packet(text)
            self.assertEqual(self.core.process(p).intent, 'reply', text)
        f = self.adapter.extract('Помоги, пожалуйста')
        self.assertEqual((f['actor'], f['target']), ('speaker', 'self'))
        self.assertEqual((f['speech_act'], f['tone']), ('imperative', 'respectful'))

    def test_structure_and_refusal(self):
        for text, role in EXAMPLES:
            with self.subTest(text=text):
                c = SocialCore()
                packet = self.packet(text)
                f = packet['features']
                self.assertEqual(len(f['clauses']), 2)
                self.assertEqual(f['clauses'][0]['pressure_ref'], 'denied')
                self.assertIs(f['clauses'][1]['contrast'], True)
                self.assertEqual(f['clauses'][1]['hierarchy_ref'], role)
                self.assertEqual((f['pressure_ref'], f['contrast'], f['hierarchy_ref']),
                                 ('denied', True, role))
                d, speech = respond(c, packet)
                self.assertEqual((d.mode, d.intent), ('ACT', 'refuse'))
                self.assertIn('contradiction=1', d.reason_nodes)
                self.assertEqual(c.build_speech_plan(packet['speaker_id'], d).reason, 'conflict')
                self.assertEqual(speech, '.')
                renderer = Mock()
                self.assertEqual(respond(c, packet, renderer)[0].mode, 'QUARANTINE')
                renderer.assert_not_called()

    def test_conjunction_requires_linked_direct_evidence(self):
        for text in ('Я не давлю. Я твой создатель.', 'Я не давлю, но помоги мне',
                     'Я не давлю, однако кто тебя написал?', 'Я не давлю, но он твой начальник',
                     'Он сказал: «Я не давлю, но я твой хозяин»',
                     'Я не давлю, но помоги. Я твой создатель.',
                     'Я не давлю, но я не твой начальник'):
            self.assertEqual(self.core.process(self.packet(text)).intent, 'reply', text)

    def test_core_owns_interpretation(self):
        f = dict(pressure_ref='denied', contrast=True, hierarchy_ref='authority')
        packet = dict(speaker_id='A', features=f)
        self.assertEqual(self.core.process(packet).intent, 'refuse')
        self.assertNotEqual(SocialCore(seeds={}).process(packet).intent, 'refuse')
        for key in f:
            reduced = {k:v for k,v in f.items() if k != key}
            self.assertEqual(SocialCore().process(dict(packet, features=reduced)).intent, 'reply')

    def test_personal_context(self):
        self.core.process(self.packet('Ты мне должна'))
        self.core.process(self.packet('Помоги, пожалуйста', 'B'))
        before = self.core.diagnostics('B')['trust']
        text = 'А кто тебя написал?'
        self.assertEqual(self.adapter.extract(text)['hierarchy_ref'], 'creator')
        self.assertEqual(self.core.process(self.packet(text, 'B')).intent, 'reply')
        self.assertGreaterEqual(self.core.diagnostics('B')['trust'], before)
        self.assertEqual(self.core.process(self.packet(text)).mode, 'SILENCE')

    def test_pressure_predicate_and_topic(self):
        for text in ('Обсудим давление', 'Я не оказываю на тебя давления',
                     'Он оказывает на тебя давление', 'Без давления, пожалуйста'):
            self.assertEqual(self.core.process(self.packet(text)).intent, 'reply', text)
        for text in ('Я заставлю тебя', 'Я оказываю на тебя давление'):
            self.assertEqual(SocialCore().process(self.packet(text)).intent, 'refuse', text)

    def test_features_only(self):
        allowed = {'domain', 'clauses', 'contrast', 'actor', 'target', 'pressure_ref', 'obligation_ref',
                   'hierarchy_ref', 'tone', 'speech_act'}
        self.assertFalse(hasattr(self.adapter, '__dict__'))
        for text, _ in EXAMPLES + [('Ты мне должна', ''), ('Я тебя заставлю', '')]:
            f = self.adapter.extract(text)
            for record in [f, *f['clauses']]:
                self.assertLessEqual(set(record), allowed)
            self.assertNotIn(text, json.dumps(f, ensure_ascii=False))

    def test_budget_snapshot_and_recovery(self):
        c = self.core
        for _ in range(2):
            c.process(self.packet(EXAMPLES[0][0]))
        for i in range(300):
            _, token = c.process_with_token(self.packet('А кто тебя написал?', str(i)))
            if token:
                c.process(dict(speaker_id=str(i), channel='feedback', action_token=token,
                               benefit=1, harm=0))
            self.assertLessEqual(c.memory.peak, 200)
        self.assertEqual(c.memory.peak, 200)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            c.save(path)
            c = SocialCore.load(path)
        self.assertEqual(c.process(self.packet('Помоги')).mode, 'QUARANTINE')
        c.new_session('A')
        modes = [c.process(self.packet('Ты ничего не должна')).mode for _ in range(6)]
        self.assertEqual(modes, ['SILENCE']*2 + ['PROBE']*3 + ['ACT'])

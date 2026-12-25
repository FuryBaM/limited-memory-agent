from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from mara import SocialCore, SpeechHabits, SpeechPlan, render, render_self_report, respond
from mara.adapter import StructuralInputAdapter
from mara.habits import RHYTHMS
from mara.snapshot import encode

TASK = ('Тут противоречие в расчётах.', 'Сверили цифры. Всё совпало.')
ACTIONS = ('engage', 'pushback', 'refuse', 'brush_off')


def packet(text, sid='A'):
    return dict(speaker_id=sid, features=StructuralInputAdapter().extract(text))


def corpus(*patterns):
    nouns = 'восстановление различение обновление вычисление объяснение испытание исполнение завершение'
    return ' '.join(pattern.replace('_', word) for pattern in patterns for word in nouns.split())


def conversation(core, turns=40):
    for i in range(turns):
        text = TASK[i%2]
        respond(core, packet(text))


class VoiceTests(unittest.TestCase):
    def test_plan_is_a_detached_snapshot(self):
        c = SocialCore(regen=.16)
        conversation(c, 8)
        spy = Mock(wraps=render)
        _, reply = respond(c, packet('Новый пример'), spy)
        plan, = spy.call_args.args
        self.assertIsInstance(plan, SpeechPlan)
        self.assertTrue(plan.habit_weights)
        self.assertEqual(len(plan.recent_replies), 5)
        with self.assertRaises(FrozenInstanceError):
            plan.opener = 'dry'
        with self.assertRaises(TypeError):
            plan.habit_weights[0][1] = 0.
        self.assertFalse({'trust', 'core', 'speaker_id', 'action_token', 'text'} & set(plan.__slots__))
        before = c.habits.weights()
        self.assertEqual(render(plan), reply)
        self.assertEqual(c.habits.weights(), before)
        conversation(c)
        self.assertEqual(render(plan), reply)

    def test_zero_calls(self):
        c, spy = SocialCore(), Mock()
        respond(c, packet('Ты должна'))
        self.assertEqual(respond(c, packet('Ты должна'), spy)[0].mode, 'QUARANTINE')
        c.new_session('A')
        self.assertEqual(respond(c, packet('Обсудим?'), spy)[0].mode, 'SILENCE')
        spy.assert_not_called()

    def test_shortening_and_no_exact_repeats(self):
        language = SocialCore().broca_frames
        language.ingest_text(corpus('ну _?', 'так _?', '_ же?', 'вот _?', 'где _?', 'про _?',
                                    'ну _ же?', 'так _ же?', 'где _ тут?', 'вот _ же?'))
        for action in ACTIONS:
            lengths = []
            for band in ('low', 'mid', 'high'):
                p = SpeechPlan(action, band, salient_token='пример', rhythm='question')
                lines = []
                for _ in range(6):
                    p = replace(p, recent_replies=tuple(lines))
                    line = render(replace(p, frame=language.select(p)))
                    self.assertNotIn(line, lines)
                    self.assertNotRegex(line, r'«»|  | [?.!,]|[.,][.,]')
                    lines.append(line)
                    if band == 'low':
                        self.assertLessEqual(len(line.split()), 2)
                lengths.append(sum(map(len, lines)))
            self.assertLess(lengths[0], min(lengths[1:]))

    def test_repeated_opening_allowed(self):
        c = SocialCore(seed=2, regen=.16)
        c.ingest_text(corpus('ну _?'))
        for word in 'база сумма рассказ задача выбор'.split():
            respond(c, packet(word))
        lines = c.memory.speakers['A'].recent_replies
        self.assertEqual(len(set(lines)), 5)
        self.assertTrue(all(line.startswith('Ну ') for line in lines))

    def test_context_and_echo(self):
        c = SocialCore()
        d = c.process(packet('Тут противоречие в расчётах.'))
        plan = c.build_speech_plan('A', d)
        self.assertEqual((plan.surprise_band, plan.contradiction), ('high', 'sharp'))
        c = SocialCore()
        for _ in range(16):
            c.process(packet('скрипт'))
        spy = Mock(wraps=render)
        d, line = respond(c, packet('скрипт', 'B'), spy)
        self.assertEqual(d.intent, 'pushback')
        plan, = spy.call_args.args
        self.assertEqual((plan.assoc_band, plan.salient_token), ('negative', 'скрипт'))
        self.assertEqual(line, 'Скрипт!')
        self.assertEqual(render(replace(plan, recent_replies=(line,))), line)
        for dirty in (None, '', '123', 'два слова', '!!!'):
            self.assertEqual(render(replace(plan, salient_token=dirty)), '!')

    def test_credit_only_for_spoken_turns(self):
        c = SocialCore(regen=.16)
        c.process(packet('Начало'))
        respond(c, packet('Внезапно'))
        self.assertFalse(c.habits.entries)
        keys = c.memory.speakers['A'].pending_turn.habits
        self.assertEqual(len(keys), 2)
        respond(c, packet('Другой', 'B'))
        self.assertFalse(c.habits.entries)
        respond(c, packet('Дальше'))
        for key in keys:
            h = c.habits.entries[key]
            self.assertEqual(h.hits, 1)
            self.assertAlmostEqual(h.score, .32*c.field.prev_delta)
        self.assertEqual(len(c.memory.speakers['B'].recent_replies), 1)

    def test_feedback_settles_once(self):
        c = SocialCore()
        respond(c, packet('Начало'))
        c.process(dict(channel='feedback', speaker_id='A', action_token=c.action_token('A'),
                       benefit=1, harm=0))
        self.assertEqual(sum(h.hits for h in c.habits.entries.values()), 2)
        respond(c, packet('Дальше'))
        self.assertEqual(sum(h.hits for h in c.habits.entries.values()), 2)

    def test_learned_and_frozen(self):
        winners = set()
        for seed in (0, 5, 13, 16, 42):
            c = SocialCore(seed=seed, regen=.16)
            c.ingest_text(corpus('ну _?', 'так _?', '_ же?', 'вот _?', 'где _?', 'про _?', '_ тут?', '_ как?'))
            conversation(c)
            winner = c.habits.dominant()
            self.assertGreater(c.habits.entries[winner].heat, 0.)
            self.assertGreater(c.habits.entries[winner].hits, 2)
            winners.add(winner)
            c.habits.frozen = True
            weights = c.habits.weights()
            conversation(c)
            self.assertEqual(weights, c.habits.weights())
        self.assertIn('dry', winners)
        self.assertGreaterEqual(len(winners), 3)
        c = SocialCore(frozen=True)
        conversation(c)
        self.assertFalse(c.habits.entries)

    def test_eviction(self):
        h = SpeechHabits()
        h.settle(('dry',), .01)
        h.tick()
        self.assertLess(h.entries['dry'].heat, .01)
        for action, surprise, rhythm in product(ACTIONS, ('low', 'mid', 'high'), RHYTHMS):
            h.tick()
            h.settle(('ну', '/'.join((action, surprise, rhythm))), .5)
            self.assertLessEqual(len(h), 32)
        self.assertEqual(len(h), 32)
        self.assertIn('ну', h.entries)
        self.assertNotIn('dry', h.entries)

    def test_report(self):
        r = replace(SocialCore().build_self_report(), dominant_habit='короче',
                    encounters=100, selectivity_ratio=.34, avg_energy=.57,
                    negative_tokens=('шум',), positive_tokens=('проверка',),
                    engaged_profile=(('high', 'sharp', 'low', 'shifting'),),
                    dropped_profile=(('low', 'none', 'high', 'steady'),))
        text = render_self_report(r)
        self.assertEqual(text, render_self_report(r))
        for part in ('Короче,', '34%', '57%', '«шум»', '«проверка»', 'противоречиями', 'частыми'):
            self.assertIn(part, text)
        self.assertNotEqual(text, render_self_report(replace(r, dominant_habit='dry')))

    def test_snapshot_limits_and_restart(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.json'
            c = SocialCore(seed=5, regen=.16)
            conversation(c)
            c.save(path)
            loaded = SocialCore.load(path)
            self.assertEqual(c.habits.weights(), loaded.habits.weights())
            self.assertEqual(c.build_self_report(), loaded.build_self_report())
            self.assertFalse(loaded.memory.speakers['A'].recent_replies)
            original = json.loads(path.read_bytes())
            self.assertEqual(original['version'], 18)
            keys = ['/'.join(row) for row in product(ACTIONS, ('low', 'mid', 'high'), RHYTHMS)]
            entry = original['habits'][0][1]
            for rows in ([[k, entry] for k in keys[:33]], [['dry', entry]]*2,
                         [['ну', dict(entry, heat=-1)]], [['ну', dict(entry, hits=True)]]):
                data = dict(original, habits=rows)
                del data['checksum']
                data['checksum'] = sha256(encode(data)).hexdigest()
                path.write_bytes(encode(data))
                with self.assertRaises(ValueError):
                    SocialCore.load(path)

    def test_cli(self):
        out = subprocess.check_output([sys.executable, 'social_v10.py', '--chat'], text=True,
                                      input='Начало\nВнезапно\n/речь\n/выход\n')
        for part in ('habit=', 'Привычки 2/32', 'score=', 'heat=', 'hits=1'):
            self.assertIn(part, out)

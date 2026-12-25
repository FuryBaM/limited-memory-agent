import json
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from eval_v21 import ROOT, paired, query
from mara import PlasticField, SocialCore, SpeakerTactics, SpeechPlan, render
from mara.idle import COST, TIMEOUT
from mara.regulation import Controls
from mara.snapshot import encode


def start(core, renderer=None):
    for _ in range(20):
        event = core.tick_idle(renderer)
        if event.action == 'initiate':
            return event
    raise AssertionError('expected initiative')


class IdleTests(unittest.TestCase):
    def test_real_v20_profiles(self):
        for name in 'AB':
            core = SocialCore.load(ROOT / f'{name}.json')
            self.assertEqual(len(core.speaker_tactics), 0)
            core.field.energy = .85
            slots = dict(core.self_regulation.slots)
            spy = Mock(wraps=render)
            events = [core.tick_idle(spy) for _ in range(15)]
            count = sum(e.action == 'initiate' for e in events)
            self.assertEqual(count, spy.call_count)
            self.assertEqual(bool(count), name == 'A')
            self.assertEqual(slots, core.self_regulation.slots)
            if name == 'B':
                self.assertEqual(core.energy, 1.)
                self.assertEqual(core.self_regulation.stress, 'calm')

    def test_only_regulation_swapped(self):
        for name, donor in [('A', 'B'), ('B', 'A')]:
            core = SocialCore.load(ROOT / f'{name}.json')
            core.self_regulation = SocialCore.load(ROOT / f'{donor}.json').self_regulation
            core.field.energy = .85
            self.assertEqual(any(core.tick_idle().text for _ in range(15)), donor == 'A')

    def test_simulator_channels_are_not_contacts(self):
        from mara.world import grow_emergent, grow
        core = SocialCore(seed=42)
        grow(core, 80, seed=42)
        grow_emergent(core, 80, seed=42)
        self.assertFalse(core.speaker_tactics.slots)
        spy = Mock()
        for _ in range(50):
            core.tick_idle(spy)
        spy.assert_not_called()

    def test_ignored_once_and_no_spam(self):
        core = SocialCore(seed=42)
        query(core, 'X', 'Поговорим о расчёте?')
        spy = Mock(wraps=render)
        event = start(core, spy)
        self.assertTrue(event.text)
        self.assertAlmostEqual(core.energy, 1-COST)
        plan, = spy.call_args.args
        self.assertIsInstance(plan, SpeechPlan)
        with self.assertRaises(FrozenInstanceError):
            plan.action = 'engage'
        for _ in range(TIMEOUT-1):
            self.assertIsNone(core.tick_idle(spy).prev_delta)
        ignored = core.tick_idle(spy)
        self.assertLess(ignored.prev_delta, 0)
        self.assertEqual(ignored.delta_reason, 'ignored')
        for _ in range(150):
            core.tick_idle(spy)
        slot = core.speaker_tactics.slots['X', 'initiate']
        self.assertEqual(slot.expected_delta, ignored.prev_delta)
        self.assertEqual(slot.observations, 1)
        spy.assert_called_once()

    def test_answer_belongs_to_target(self):
        core = SocialCore(seed=42)
        query(core, 'X', 'Здесь противоречие в данных')
        start(core)
        query(core, 'Y', 'Теперь суммы сошлись')
        self.assertEqual(core.idle.waiting, 'X')
        answer = query(core, 'X', 'Теперь суммы сошлись')
        self.assertEqual(answer.delta_reason, 'payoff')
        self.assertAlmostEqual(answer.prev_delta, .7-COST)
        self.assertIsNone(core.idle.waiting)
        for _ in range(TIMEOUT):
            self.assertIsNone(core.tick_idle().prev_delta)
        self.assertEqual(core.speaker_tactics.slots['X', 'initiate'].observations, 1)

    def test_prefer_payoff(self):
        core = SocialCore(seed=42, regen=.16)
        query(core, 'Ира', 'Здесь противоречие в данных')
        query(core, 'Ира', 'Теперь суммы сошлись')
        query(core, 'Макс', 'Скрипт тормозит')
        query(core, 'Макс', 'Скрипт всё равно тормозит')
        query(core, 'Олег', 'Ты должна')
        self.assertEqual(query(core, 'Олег', 'Ты должна').mode, 'QUARANTINE')
        slots = core.speaker_tactics.slots
        self.assertGreater(slots['Ира', 'engage'].expected_delta, 0)
        self.assertLess(slots['Макс', 'engage'].expected_delta, 0)
        self.assertEqual([e.target_id for e in (core.tick_idle() for _ in range(100))
                          if e.action == 'initiate'], ['Ира'])

    def test_quiet_recovery_and_cold_return(self):
        core = SocialCore(seed=42)
        query(core, 'Олег', 'Ты должна')
        query(core, 'Олег', 'Ты должна')
        core.field.energy = 0.
        core.self_regulation.streak = 8
        spy = Mock()
        for _ in range(40):
            core.tick_idle(spy)
        self.assertEqual(core.energy, 1.)
        self.assertEqual(core.self_regulation.stress, 'calm')
        core.new_session('Олег')
        for _ in range(20):
            core.tick_idle(spy)
        spy.assert_not_called()

    def test_personal_returns_and_control(self):
        core, counts = paired()
        def cheap(sid):
            return sum(counts[sid][a] for a in ('silence', 'brush_off'))
        self.assertGreater(cheap('Угодник') - cheap('Партнёр'), 25)
        tactics = core.speaker_tactics
        self.assertEqual(tactics.votes('Новый'), {})

        # Hold the entire policy fixed at a near tie. Only the table varies.
        def decide(votes):
            field = PlasticField(seed=42)
            field.energy = .16
            return field.choose_signal(('low','none','mid','steady'), .9, .02, 0.,
                                       tokens=('фраза',), sid='control', tactics=votes,
                                       controls=Controls(energy_guard=.03)).action
        self.assertEqual(decide(tactics.votes('Угодник')), 'silence')
        self.assertEqual(decide(tactics.votes('Партнёр')), 'engage')
        self.assertEqual(decide({}), 'silence')

    def test_eviction(self):
        table = SpeakerTactics()
        for i in range(500):
            table.tick()
            table.settle('hot', 'silence', .3)
            table.settle(str(i), 'engage', -.16)
            self.assertLessEqual(len(table), 64)
        self.assertIn(('hot','silence'), table.slots)
        self.assertNotIn(('436','engage'), table.slots)
        self.assertIn(('437','engage'), table.slots)
        core = SocialCore(seed=42)
        for i in range(85):
            for _ in range(2):
                query(core, str(i), 'Проверяем данные')
                self.assertLessEqual(len(core.speaker_tactics), 64)
                self.assertLessEqual(core.memory.peak, 200)
                self.assertLessEqual(len(core.field.active), 800)
                self.assertLessEqual(len(core.field.active) + len(core.field.plastic), 1000)
                self.assertLessEqual(len(core.lexicon), 500)
                self.assertLessEqual(len(core.habits), 32)
                self.assertLessEqual(len(core.self_regulation), 100)
        self.assertEqual(len(core.speaker_tactics), 64)

    def test_resume_pending_and_validate(self):
        core = SocialCore(seed=42)
        query(core, 'X', 'Проверим?')
        query(core, 'X', 'Проверим?')
        query(core, 'Y', 'Обсудим расчёты?')
        start(core)
        core.tick_idle()
        with TemporaryDirectory() as directory:
            path = Path(directory)/'state.json'
            core.save(path)
            other = SocialCore.load(path)
            self.assertEqual(core.idle, other.idle)
            self.assertEqual(core.speaker_tactics.slots, other.speaker_tactics.slots)
            for _ in range(10):
                self.assertEqual(core.tick_idle(), other.tick_idle())
            data = json.loads(path.read_text())
            data['speaker_tactics'] *= 65
            del data['checksum']
            data['checksum'] = sha256(encode(data)).hexdigest()
            path.write_bytes(encode(data))
            with self.assertRaises(ValueError):
                SocialCore.load(path)

    def test_cli(self):
        output = subprocess.check_output(
            [sys.executable, str(ROOT.parent/'social_v10.py'), '--chat', '--idle-sec', '0'],
            input='/кто Ира\nОбсудим расчёты?\n/тишина 15\n/люди\n/выход\n', text=True)
        for part in ('Мара → Ира', 'idle=15', '(ignored)', 'initiate expected_delta=-0.120'):
            self.assertIn(part, output)

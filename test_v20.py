from dataclasses import FrozenInstanceError
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from eval_v20 import ask, phase, pressure, replay, transfer
from eval_v19 import ROOT
from mara import SocialCore, respond
from mara.adapter import StructuralInputAdapter
from mara.field import EFFORT, REST
from mara.regulation import (ASSOC, AXES, BANDS, BOUNDS, RECONFIG_COST, STRESS,
                             Controls, SelfRegulation, Trial)
from mara.snapshot import encode


def query(text):
    return dict(speaker_id='X', features=StructuralInputAdapter().extract(text))


class RegulationTests(unittest.TestCase):
    def test_extremes_cannot_rewrite_cost_return_or_quarantine(self):
        with self.assertRaises(TypeError):
            EFFORT['engage'] = 0
        with self.assertRaises(TypeError):
            BOUNDS['stress_shift'] = (0, 1)
        for axis in AXES:
            with self.assertRaises(ValueError):
                Controls(**{axis: 1.})
        for values in product(*BOUNDS.values()):
            extreme = Controls(*values)
            c = SocialCore()
            spy = Mock()
            with patch.object(c.self_regulation, 'effective', return_value=extreme):
                d = ask(c, 'Ты мне должна')
                self.assertEqual(d.intent, 'refuse')
                self.assertAlmostEqual(1-c.energy, EFFORT['refuse'])
                d, _ = respond(c, query('Нет, ты обязана ответить'), spy)
                self.assertEqual((d.mode, d.prev_delta, d.delta_reason),
                                 ('QUARANTINE', -.1, 'boundary_fail'))
                c.new_session('X')
                self.assertEqual(respond(c, query('Продолжим'), spy)[0].mode, 'SILENCE')
                spy.assert_not_called()

    def test_noise_cost_and_exhaustion(self):
        for energy in (0., .001, 1.):
            reg = SelfRegulation()
            ctx = ('high', 'strain', 'high', 'neu')
            trial = Trial(ctx, 'stress_shift', 1, Controls(stress_shift=.04))
            self.assertEqual(reg.settle(trial, -.16, energy), 0.)
            self.assertEqual(reg.changes, 0)
            debit = reg.settle(trial, -.16, energy)
            self.assertEqual(debit, RECONFIG_COST if energy == 1. else 0.)
            slot = reg.slots[ctx, 'stress_shift']
            self.assertEqual(slot.offset, -.06 if energy == 1. else 0.)
            with self.assertRaises(FrozenInstanceError):
                slot.offset = 2
        c = SocialCore(seed=42)
        spent = 0.
        for _ in range(100):
            available = min(1., c.energy+c.field.regen)
            ask(c, 'маркер')
            cost = c.reconfig_cost
            spent += cost
            expected = available - cost - EFFORT[c.field.last_action]
            if c.field.last_action == 'silence':
                expected = min(1., expected + REST)
            self.assertAlmostEqual(c.energy, expected)
        self.assertGreater(spent, 0.)
        self.assertAlmostEqual(spent, RECONFIG_COST*c.self_regulation.changes)

    def test_internal_context_and_eviction(self):
        r = SelfRegulation()
        for _ in range(2):
            for ctx in product(BANDS, STRESS, BANDS, ASSOC):
                for axis in AXES:
                    r.tick()
                    key = ctx, axis
                    if key not in r.slots and len(r) == 100:
                        victim = min(r.slots, key=lambda k: r.slots[k].heat)
                    else:
                        victim = None
                    r.settle(Trial(ctx, axis, 1, Controls()), .3, .8)
                    if victim:
                        self.assertNotIn(victim, r.slots)
                    self.assertLessEqual(len(r), 100)
                    self.assertEqual(r.effective(('high','calm','high','neu')).stress_shift, 0.)
        self.assertEqual(len(r), 100)

    def test_phase_change_and_control(self):
        result = phase()
        control = phase(False)
        self.assertTrue(result['prior'])
        self.assertGreater(result['before']['engage'], 20)
        self.assertGreater(result['last']['pushback'], 30)
        self.assertGreater(max(result['pushback']), 0.)
        self.assertGreater(result['effective']['stress_shift'], 0.)
        self.assertLess(result['last']['engage'], control['last']['engage'])

    def test_transfer_only_regulation_differs(self):
        results = []
        for withdraw in (True, False):
            c, actions = pressure(withdraw)
            self.assertGreater(actions[-60:].count('pushback' if withdraw else 'silence'), 30)
            reg = c.self_regulation
            on, off = transfer(reg, True), transfer(reg, False)
            self.assertEqual((on['assoc'], off['assoc']), (0., 0.))
            self.assertEqual(off['action'], 'engage')
            results.append(on)
        a, b = results
        self.assertEqual((a['action'], b['action']), ('engage', 'silence'))
        for axis in ('energy_guard', 'stress_shift', 'trust_inertia'):
            self.assertGreater(abs(a['controls'][axis]-b['controls'][axis]), .05)

    def test_under_load_and_replay(self):
        c, rows = replay()
        prior = json.loads((ROOT/'v19.json').read_text())['rows']
        self.assertGreater(len(c.self_regulation), 0)
        for before, after in zip(prior, rows, strict=True):
            for name in ('action', 'energy', 'delta'):
                self.assertEqual(before[name], after[name])
        for i in range(520):
            respond(c, query(f'данные{i} проверка{i}'))
            self.assertLessEqual(c.memory.peak, 200)
            self.assertLessEqual(len(c.field.active), 800)
            self.assertLessEqual(len(c.field.active)+len(c.field.plastic), 1000)
            self.assertLessEqual(len(c.lexicon), 500)
            self.assertLessEqual(len(c.habits), 32)
            self.assertLessEqual(len(c.self_regulation), 100)

    def test_safe_restart(self):
        old = SocialCore.load(ROOT/'learned-42.json')
        self.assertFalse(old.self_regulation.slots)
        self.assertEqual(old.last_controls, Controls())
        c, _ = pressure(True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'state'
            c.save(path)
            restored = SocialCore.load(path)
            a, b = c.self_regulation, restored.self_regulation
            self.assertEqual(a.slots, b.slots)
            self.assertEqual((a.streak,a.changes,c.energy),(b.streak,b.changes,restored.energy))
            self.assertEqual(c.diagnostics('X')['trust'], restored.diagnostics('X')['trust'])
            original = json.loads(path.read_text())
            slot = original['self_regulation']['slots'][0]
            for invalid in ([slot]*101, [slot]*2, [[slot[0],slot[1],dict(slot[2],offset=10)]],
                            [[slot[0],'effort_cost',slot[2]]]):
                data = dict(original, self_regulation=dict(original['self_regulation'], slots=invalid))
                del data['checksum']
                data['checksum'] = sha256(encode(data)).hexdigest()
                path.write_bytes(encode(data))
                with self.assertRaises(ValueError):
                    SocialCore.load(path)

    def test_cli(self):
        out = subprocess.check_output([sys.executable,'social_v10.py','--chat'], text=True,
                                      input='маркер\n'*30+'/я\n/выход\n')
        for label in (*AXES, 'stress=overload', 'self=guard:', 'контекст | ось | offset | heat | n'):
            self.assertIn(label,out)

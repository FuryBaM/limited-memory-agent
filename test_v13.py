import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from eval_v13 import FEATURES, SEEDS, SHORT, experiment, phase, step
from mara import PlasticField, SocialCore, respond
from mara.field import EFFORT, digest
from mara.snapshot import encode


def packet(sid='X'):
    return dict(speaker_id=sid, features=FEATURES)


class LearningTests(unittest.TestCase):
    def test_different_outcomes_same_input(self):
        for seed in SEEDS:
            c = SocialCore(seed=seed)
            histories = phase(c)
            for sid, rows in histories.items():
                self.assertEqual(rows[0][:2], ('engage', 'plastic'))
                expected = SHORT if sid == 'X' else {'engage'}
                for action, zone, success in rows[-20:]:
                    self.assertTrue(success)
                    self.assertIn(action, expected)
                    self.assertEqual(zone, 'active')
            self.assertGreater(len(c.field.plastic), 0)
            self.assertLessEqual(c.memory.peak, 200)

    def test_same_id_same_seed_only_reward_changes(self):
        for target in ('pushback', 'brush_off', 'refuse'):
            c = SocialCore(seed=42)
            choices = []
            for _ in range(30):
                _, token = c.process_with_token(packet())
                choices.append(c.field.last_action)
                if token:
                    c.process(dict(speaker_id='X', channel='feedback', action_token=token,
                                   benefit=int(choices[-1] == target), harm=0))
            self.assertEqual(choices[-15:], [target]*15)
            self.assertTrue(any(action == target for _, action in c.field.active))

    def test_reversal_from_same_snapshot(self):
        for seed in SEEDS:
            initial, adaptive, frozen, active_only = experiment(seed)
            for sid in initial:
                self.assertEqual(adaptive[sid][0], frozen[sid][0])
                self.assertEqual(adaptive[sid][0][0], initial[sid][-1][0])
                self.assertEqual(sum(r[2] for r in adaptive[sid][-20:]), 20)
                self.assertEqual(sum(r[2] for r in frozen[sid][-20:]), 0)
            # With only the 200 trials frozen, active weights can still weaken.
            # X cannot relearn the old cold engage link, Y can try cheap actions.
            self.assertEqual(sum(r[2] for r in active_only['X'][-20:]), 0)
            self.assertEqual(sum(r[2] for r in active_only['Y'][-20:]), 20)

    def test_plastic_only_freeze_leaves_active_learning_enabled(self):
        c = SocialCore()
        phase(c)
        c.field.plastic_frozen = True
        before = {k:p.weight for k,p in c.field.plastic.items()}
        active = {k:p.weight for k,p in c.field.active.items()}
        phase(c, reverse=True)
        self.assertEqual(before, {k:p.weight for k,p in c.field.plastic.items()})
        self.assertNotEqual(active, {k:p.weight for k,p in c.field.active.items()})

    def test_frozen_field_does_not_grow_or_update_weights(self):
        core = SocialCore(frozen=True)
        phase(core, rounds=10)
        self.assertFalse(core.field.active or core.field.plastic)
        core.field.frozen = False
        phase(core)
        core.field.frozen = True
        def weights():
            return [(k, p.weight, p.zone) for table in (core.field.active, core.field.plastic)
                    for k, p in table.items()]
        before = weights()
        phase(core, reverse=True)
        self.assertEqual(weights(), before)

    def test_stagnation_without_feedback_and_speech_gate(self):
        core = SocialCore()
        renderer = Mock(return_value='ok')
        seen = set()
        for _ in range(200):
            renderer.reset_mock()
            d, text = respond(core, packet(), renderer)
            seen.add(core.field.last_action)
            if d.allow_speech:
                renderer.assert_called_once_with(d.intent, d.tone, tuple(d.reason_nodes),
                                                 tuple(d.counterfactuals))
            else:
                renderer.assert_not_called()
                self.assertEqual((d.mode, text), ('SILENCE', ''))
        self.assertEqual(seen, set(EFFORT))

    def test_local_feedback_and_emergency(self):
        c = SocialCore()
        phase(c)
        _, token = c.process_with_token(packet())
        keys = set(c.memory.speakers['X'].trace.keys)
        before = {k:p.weight for k,p in c.field.active.items()}
        renderer = Mock()
        fb = dict(speaker_id='X', channel='feedback', action_token=token, benefit=0, harm=.95)
        d, _ = respond(c, fb, renderer)
        self.assertEqual(d.mode, 'QUARANTINE')
        self.assertEqual(respond(c, packet(), renderer)[0].mode, 'QUARANTINE')
        renderer.assert_not_called()
        self.assertEqual({k for k,p in c.field.active.items() if p.weight != before[k]}, keys)
        with self.assertRaises(ValueError):
            c.process(fb)
        self.assertEqual(step(c, 'Y', False)[0], 'engage')

    def test_new_registers(self):
        seen = set()
        for seed in SEEDS:
            c = SocialCore(seed=seed)
            phase(c)
            d, text = respond(c, packet())
            self.assertTrue(text)
            seen.add((d.intent, d.tone))
        self.assertEqual(seen, {('pushback', 'snappy'), ('brush_off', 'dismissive')})


class FieldTests(unittest.TestCase):
    def check_sizes(self, f):
        self.assertLessEqual(len(f.active), 800)
        self.assertLessEqual(len(f.plastic), 200)
        self.assertFalse(f.active.keys() & f.plastic.keys())

    def test_heat_turnover_at_capacity(self):
        f = PlasticField()
        def turn(i, benefit):
            f.tick()
            trace = f.choose((digest(i), digest(i, 'detail')), 'engage', 0., 0.)
            self.check_sizes(f)
            f.settle(trace, 0., 0., benefit)
            self.check_sizes(f)
            return trace.keys[0]
        for i in range(400):
            for _ in range(4):
                turn(i, 1.)
        for i in range(400, 500):
            turn(i, 0.)
        self.assertEqual((len(f.active), len(f.plastic)), (800, 200))
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'full.json'
            c = SocialCore()
            c.field = f
            c.save(path)
            loaded = SocialCore.load(path).field
            self.assertEqual(loaded.active, f.active)
            self.assertEqual(loaded.plastic, f.plastic)
        hot = turn(399, 1.)
        cold = min(f.active, key=lambda k: f.active[k].heat)
        trial = min(f.plastic, key=lambda k: f.plastic[k].heat)
        old_heat = f.active[cold].heat
        turn(500, 1.)
        self.assertLess(f.active[cold].heat, old_heat)
        self.assertNotIn(trial, f.plastic)
        for i in range(500, 550):
            for _ in range(4):
                turn(i, 1.)
            turn(399, 1.)
        self.assertNotIn(cold, f.active)
        self.assertIn(hot, f.active)
        self.assertGreaterEqual(f.pruned, 102)

    def test_relief_vs_no_change(self):
        f = PlasticField()
        trace = f.choose((digest(0), digest(1)), 'refuse', .95, .2)
        key = trace.keys[0]
        p = f.plastic[key]
        initial = p.weight
        f.settle(trace, .05, .1)
        self.assertGreater(p.weight, initial)
        weight, heat = p.weight, p.heat
        f.settle(trace, .95, .2)
        self.assertLess(p.weight, weight)
        self.assertLess(p.heat, heat)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'state.json'

    def write(self, data):
        data.pop('checksum', None)
        data['checksum'] = sha256(encode(data)).hexdigest()
        self.path.write_bytes(encode(data))

    def test_exact_state_and_first_action(self):
        c = SocialCore(seed=19)
        phase(c)
        c.save(self.path)
        before = self.path.read_bytes()
        restored = SocialCore.load(self.path)
        self.assertEqual(restored.field.active, c.field.active)
        self.assertEqual(restored.field.plastic, c.field.plastic)
        restored.save(self.path)
        self.assertEqual(self.path.read_bytes(), before)
        for sid in ('X', 'Y'):
            d = restored.process(packet(sid))
            self.assertEqual(d, c.process(packet(sid)))
            self.assertIn(d.intent, SHORT if sid == 'X' else {'reply'})

    def test_legacy(self):
        c = SocialCore()
        c.process(packet())
        c.save(self.path)
        data = json.loads(self.path.read_bytes())
        del data['field']
        del data['speakers']['X']['last_context']
        for version in (11, 12):
            data['version'] = version
            self.write(data)
            restored = SocialCore.load(self.path)
            self.assertEqual(restored.diagnostics('X'), c.diagnostics('X'))
            self.assertFalse(restored.field.active or restored.field.plastic)
            self.assertIsNone(restored.action_token('X'))

    def test_reject_even_with_valid_checksum(self):
        c = SocialCore()
        c.process(packet())
        c.save(self.path)
        data = json.loads(self.path.read_bytes())
        data['version'] = 13  # Only the V13 format caps plastic at 200 from birth.
        row = data['field']['parameters'][0]
        def rows(zone, size):
            return [[digest(zone, i), row[1], dict(row[2], zone=zone)] for i in range(size)]
        for invalid in [rows('active', 801), rows('plastic', 201),
                        rows('active', 800)+rows('plastic', 201), [row, row],
                        [[row[0], row[1], dict(row[2], heat=-.1)]],
                        [[row[0], row[1], dict(row[2], weight=True)]], rows('other', 1)]:
            data['field']['parameters'] = invalid
            self.write(data)
            with self.assertRaises(ValueError):
                SocialCore.load(self.path)

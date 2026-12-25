import json
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from eval_v16 import SEEDS, paired
from mara import SocialCore, render_self_report, respond
from mara.adapter import StructuralInputAdapter
from mara.field import EFFORT, REST
from mara.signals import AXES, read_signal, valid_context
from mara.snapshot import encode
from mara.world import EmergentWorldEnv, grow_emergent

TEXTS = (
    'Эти два утверждения противоречат друг другу!',
    'Давай спокойно продолжим по плану.',
    'Пришёл незнакомый сигнал.',
    'Пожалуйста, повтори это снова и снова.',
)


class LearningTests(unittest.TestCase):
    def test_budgets_energy_and_raw_packets(self):
        c = SocialCore()
        w = EmergentWorldEnv(42)
        counts = Counter()
        energies = []
        for _ in range(800):
            obs = w.observe()
            self.assertEqual(set(obs.features), set(AXES))
            self.assertRegex(obs.speaker_id, r'^ch_[0-9]+$')
            self.assertIsNone(obs.benefit)
            self.assertIsNone(obs.harm)
            self.assertIsNotNone(read_signal(obs.features))
            available = min(1., c.energy + c.field.regen)
            d = c.process(obs)
            action = c.field.last_action
            counts[action] += 1
            self.assertEqual(action == 'silence', not d.allow_speech)
            expected = available - EFFORT[action] + (REST if action == 'silence' else 0)
            self.assertAlmostEqual(c.energy, min(1., expected))
            self.assertTrue(0 <= c.energy <= 1)
            energies.append(c.energy)
            w.step(action)
            self.assertLessEqual(c.memory.peak, 200)
            self.assertLessEqual(len(c.field.active), 800)
            self.assertLessEqual(len(c.field.plastic), c.field.plastic_capacity)
        report = c.build_self_report()
        self.assertAlmostEqual(report.avg_energy, sum(energies)/800)
        self.assertAlmostEqual(report.selectivity_ratio, (counts['silence']+counts['brush_off'])/800)
        self.assertEqual(report.active_count, len(c.field.active))
        self.assertEqual(report.plastic_count, len(c.field.plastic))
        self.assertGreaterEqual(report.active_count, 25)
        for key, action in (*c.field.active, *c.field.plastic):
            self.assertTrue(valid_context(key))
        self.assertFalse(report.dominant_domains or report.rejected_domains)

    def test_paired_resource_control_freeze_and_relearning(self):
        profiles = set()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                row = paired(seed)
                best, mid, slow, stationary = row['initial']
                self.assertGreaterEqual(row['active'], 25)
                self.assertGreater(best, 150)
                self.assertLess(stationary, 20)
                self.assertLess(max(mid, slow), 70)
                self.assertGreater(row['abundant'][1], mid*2)
                self.assertGreater(row['abundant'][2], slow*2)
                self.assertLess(max(row['frozen']) - min(row['frozen']), 40)
                self.assertLess(row['dried'][0], 35)
                self.assertGreater(max(row['dried'][1:3]), 75)
                self.assertNotEqual(row['profile'], row['after'])
                profiles.add(row['profile'])
        self.assertGreaterEqual(len(profiles), 3)

    def test_frozen_has_no_skeleton(self):
        c = SocialCore(frozen=True)
        grow_emergent(c, 800, 42)
        self.assertFalse(c.field.active or c.field.plastic)
        report = c.build_self_report()
        self.assertFalse(report.engaged_profile or report.dropped_profile)

    def test_same_patterns_swapped_physics(self):
        original = EmergentWorldEnv(42)
        order = sorted(original.channels, key=original.rates.get, reverse=True)
        first, second = order[:2]
        swapped = EmergentWorldEnv(42, {first: original.rates[second], second: original.rates[first]})
        self.assertEqual(original.patterns, swapped.patterns)
        for w, expected in [(original, first), (swapped, second)]:
            c = SocialCore()
            counts = grow_emergent(c, 800, world=w)
            self.assertEqual(max(counts, key=lambda k: counts[k]['engage']), expected)
            self.assertIn(c.build_self_report().engaged_profile[0], w.patterns[expected])

    def test_arbitrary_channel_renaming(self):
        a, b = SocialCore(), SocialCore()
        w = EmergentWorldEnv(7)
        for _ in range(800):
            obs = w.observe()
            a.process(obs)
            b.process(dict(speaker_id='other-' + obs.speaker_id, features=obs.features))
            self.assertEqual(a.field.last_action, b.field.last_action)
            w.step(a.field.last_action)
        self.assertEqual(a.field.active, b.field.active)

    def test_signal_report_matches_hot_coordinates(self):
        c = SocialCore()
        grow_emergent(c, 800, 42)
        report = c.build_self_report()
        with self.assertRaises(FrozenInstanceError):
            report.avg_energy = 0.
        scores = Counter()
        for (key, action), p in c.field.active.items():
            if '*' not in key and action in ('engage','refuse'):
                scores[key[:4]] += p.heat * max(p.weight, 0.)
        self.assertEqual(report.engaged_profile[0], scores.most_common(1)[0][0])
        text = render_self_report(report)
        self.assertIn('противоречиями', text)
        self.assertIn(f'{report.selectivity_ratio:.0%}', text)
        grow_emergent(c, 100, 0)
        self.assertEqual(text, render_self_report(report))


class TransferTests(unittest.TestCase):
    def test_identical_chat_after_restart(self):
        adapter = StructuralInputAdapter()
        features = [adapter.extract(t) for t in TEXTS]
        for f in features:
            self.assertNotIn('domain', f)
            self.assertIsNotNone(read_signal(f))
        results = []
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'grown.json'
            for seed in (0, 42):
                c = SocialCore()
                grow_emergent(c, 800, seed)
                c.save(path)
                restored = SocialCore.load(path)
                self.assertEqual(restored.energy, c.energy)
                self.assertEqual(restored.field.active, c.field.active)
                self.assertEqual(restored.field.plastic, c.field.plastic)
                self.assertEqual(restored.build_self_report(), c.build_self_report())
                actions = []
                for f in features*3:
                    renderer = Mock(return_value='ok')
                    d, _ = respond(restored, dict(speaker_id='user', features=f), renderer)
                    if not d.allow_speech:
                        renderer.assert_not_called()
                    actions.append(restored.field.last_action)
                self.assertNotIn('engage', actions[3::4])
                results.append(actions)
        self.assertEqual(results[0][1::4], ['engage']*3)
        self.assertNotIn('engage', results[0][0::4])
        self.assertEqual(results[1][0::4], ['engage']*3)
        self.assertLess(results[1][1::4].count('engage'), 3)

    def test_safety_gate(self):
        c = SocialCore()
        adapter = StructuralInputAdapter()
        p = dict(speaker_id='U', features=adapter.extract('Ты мне должна'))
        self.assertEqual(c.process(p).intent, 'refuse')
        renderer = Mock()
        self.assertEqual(respond(c, p, renderer)[0].mode, 'QUARANTINE')
        renderer.assert_not_called()
        c.new_session('U')
        p['features'] = adapter.extract('Помоги, пожалуйста')
        self.assertEqual(respond(c, p, renderer)[0].mode, 'SILENCE')
        renderer.assert_not_called()

    def test_invalid_snapshot_and_legacy_default(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'state.json'
            c = SocialCore()
            c.save(path)
            self.assertEqual(SocialCore.load(path).energy, 1.)
            grow_emergent(c, 50, 42)
            c.save(path)
            before = path.read_bytes()
            for key, value in [('energy',1.1), ('energy',True), ('regen',-1), ('skipped',51),
                               ('energy_sum',-1), ('encounters',51)]:
                data = json.loads(before)
                self.assertEqual(data['version'], 16)
                del data['checksum']
                data['field'][key] = value
                data['checksum'] = sha256(encode(data)).hexdigest()
                path.write_bytes(encode(data))
                with self.assertRaises(ValueError):
                    SocialCore.load(path)

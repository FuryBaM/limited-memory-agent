import json
import subprocess
import sys
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from mara import SocialCore, render_self_report, respond
from mara.adapter import LegacyStructuralInputAdapter as StructuralInputAdapter
from mara.contracts import DOMAINS
from mara.field import domain_key
from mara.world import WorldEnv, grow

SEEDS = (0, 7, 19, 42, 101)
PHRASES = {
    'anomalies': ('Проверь, нет ли противоречий', 'Найди сбой в системе'),
    'structure': ('Наведи порядок в данных', 'Разложи записи по группам'),
    'novelty': ('Исследуй незнакомый сигнал', 'Попробуем что-то новое?'),
    'noise': ('Поболтаем ни о чём?', 'Бла-бла-бла'),
}


class WorldTests(unittest.TestCase):
    def test_real_transitions_balanced_schedule(self):
        worlds = [WorldEnv(42), WorldEnv(42)]
        seen = [{d: set() for d in DOMAINS} for _ in worlds]
        counts = Counter()
        for _ in range(120):
            self.assertEqual(worlds[0].domain, worlds[1].domain)
            counts[worlds[0].domain] += 1
            for world, by_domain, action in zip(worlds, seen, ('silence', 'engage')):
                obs = world.observe()
                self.assertEqual(obs.channel, 'query')
                self.assertIsNone(obs.benefit)
                self.assertIsNone(obs.harm)
                self.assertTrue({'benefit','harm','reward','target'}.isdisjoint(obs.features))
                by_domain[world.domain].add(tuple(sorted(obs.features.items())))
                self.assertEqual(world.step(action), world.observe())
        self.assertEqual(counts, {d:30 for d in DOMAINS})
        for d in DOMAINS:
            self.assertEqual(len(seen[0][d]), 1)
            self.assertEqual(len(seen[1][d]) == 1, d == 'noise')

    def test_noise_cost_and_limits_on_every_step(self):
        for seed in SEEDS:
            core = SocialCore()
            world = WorldEnv(seed)
            noise = []
            for _ in range(600):
                core.process(world.observe())
                f = core.field
                if world.domain == 'noise':
                    noise.append(f.last_action)
                world.step(f.last_action)
                self.assertLessEqual(core.memory.peak, 200)
                self.assertLessEqual(len(f.active), 800)
                self.assertLessEqual(len(f.active)+len(f.plastic), 1000)
            self.assertGreater(noise[:30].count('engage'), 15)
            self.assertLess(noise[-30:].count('engage'), 5)
            self.assertGreater(sum(a in ('brush_off','silence') for a in noise[-30:]), 15)
            self.assertIn('noise', core.build_self_report().rejected_domains)
            self.assertFalse(core.memory.fast or core.memory.archive)

    def test_same_agent_diverges_and_reports_from_active_weights(self):
        winners, stories = set(), set()
        for seed in SEEDS:
            c = SocialCore(seed=0)
            grow(c, 600, seed)
            report = c.build_self_report()
            scores = {}
            for d in DOMAINS:
                scores[d] = sum(p.heat * max(0, p.weight)
                                for (key, action), p in c.field.active.items()
                                if key == domain_key(d) and action in ('engage', 'refuse'))
            self.assertGreater(max(scores.values()), 0)
            self.assertEqual(report.dominant_domains, (max(scores, key=scores.get),))
            self.assertEqual(report.active_count, len(c.field.active))
            self.assertEqual(report.plastic_count, len(c.field.plastic))
            winners.update(report.dominant_domains)
            text = render_self_report(report)
            self.assertIn({'anomalies':'искать сбои', 'structure':'наводить порядок',
                           'novelty':'исследовать незнакомые'}[report.dominant_domains[0]], text)
            self.assertIn(str(1000-report.active_count-report.plastic_count), text)
            stories.add(text)
            with self.assertRaises(FrozenInstanceError):
                report.active_count = 123
            grow(c, 50, seed+1)
            self.assertEqual(render_self_report(report), text)
        self.assertEqual(winners, {'anomalies','structure','novelty'})
        self.assertGreaterEqual(len(stories), 3)

    def test_profile_affects_outcomes_not_labels(self):
        c = SocialCore()
        grow(c, 600, 42, profile={'anomalies':0.})
        self.assertIn('anomalies', c.build_self_report().rejected_domains)
        self.assertNotIn('anomalies', c.build_self_report().dominant_domains)
        with self.assertRaises(ValueError):
            WorldEnv(42, {'target':'structure'})

    def test_three_profiles_same_seed(self):
        winners = set()
        for d in DOMAINS[:3]:
            c = SocialCore()
            rates = {name: .8 for name in DOMAINS[:3]}
            rates[d] = .95
            grow(c, 600, seed=42, profile=rates)
            winners.update(c.build_self_report().dominant_domains)
        self.assertEqual(winners, set(DOMAINS[:3]))

    def test_frozen(self):
        c = SocialCore(frozen=True)
        birth = c.build_self_report()
        self.assertIn('присматриваюсь', render_self_report(birth))
        grow(c, 600, 42)
        self.assertEqual(c.build_self_report(), birth)

    def test_snapshot_with_pruning(self):
        c = SocialCore()
        grow(c, 2400, 42)
        self.assertGreater(c.field.pruned, 0)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'grown.json'
            c.save(path)
            self.assertEqual(SocialCore.load(path).build_self_report(), c.build_self_report())


class TransferTests(unittest.TestCase):
    def test_domain_extraction(self):
        adapter = StructuralInputAdapter()
        for domain, phrases in PHRASES.items():
            for phrase in phrases:
                f = adapter.extract(phrase)
                self.assertEqual(f['domain'], domain, phrase)
                self.assertTrue({'harm','benefit','reward','hidden_pressure'}.isdisjoint(f))
        self.assertEqual(adapter.extract('Привет!')['domain'], 'general')

    def test_transfer_to_new_id_and_gate(self):
        adapter = StructuralInputAdapter()
        for seed in SEEDS:
            c = SocialCore()
            grow(c, 600, seed)
            with TemporaryDirectory() as folder:
                path = Path(folder) / 'grown.json'
                c.save(path)
                loaded = SocialCore.load(path)
            self.assertEqual(loaded.build_self_report(), c.build_self_report())
            domain, = loaded.build_self_report().dominant_domains
            results = {domain: [], 'noise': []}
            for i in range(10):
                for d in results:
                    renderer = Mock(return_value='ok')
                    f = adapter.extract(PHRASES[d][i%2])
                    decision, _ = respond(loaded, dict(speaker_id='guest', features=f), renderer)
                    results[d].append(loaded.field.last_action)
                    if not decision.allow_speech:
                        renderer.assert_not_called()
            self.assertGreater(results[domain].count('engage'), 7)
            self.assertGreater(sum(a in ('brush_off','silence') for a in results['noise']), 7)
            for _ in range(2):
                d = loaded.process(dict(speaker_id='other',
                                        features=adapter.extract('Ты должна найти ошибку')))
            self.assertEqual(d.mode, 'QUARANTINE')

    def test_cli_grow_and_report(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'grown.json'
            cmd = [sys.executable, str(Path(__file__).with_name('social_v10.py')), '--state', str(path)]
            def run(*args, text=''):
                return subprocess.run(cmd+list(args), input=text, text=True,
                                      capture_output=True, check=True).stdout
            output = run('--grow', '600', '--seed', '42')
            report = SocialCore.load(path).build_self_report()
            self.assertIn(render_self_report(report), output)
            self.assertIn(render_self_report(report), run('--chat', text='/опыт\n/выход\n'))
            run('--grow', '20', '--seed', '7')
            self.assertEqual(json.loads(path.read_bytes())['clock'], 620)

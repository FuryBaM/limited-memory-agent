import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from eval_v14 import (CONTINUE, ESCALATE, REQUEST, SEEDS, SHORT, experiment,
                      phase, successful)
from mara import SocialCore
from mara.adapter import LegacyStructuralInputAdapter as StructuralInputAdapter
from mara.field import EFFORT, digest
from mara.snapshot import encode


def packet(text=REQUEST, sid='A'):
    return dict(speaker_id=sid, channel='query', features=StructuralInputAdapter().extract(text))


class ClosedLoopTests(unittest.TestCase):
    def test_text_reversal_and_ablation(self):
        original = SocialCore.process

        def query_only(core, obs):
            self.assertEqual(set(obs), {'channel', 'speaker_id', 'features'})
            self.assertEqual(obs['channel'], 'query')
            self.assertTrue({'benefit', 'harm'}.isdisjoint(obs['features']))
            return original(core, obs)

        with patch.object(SocialCore, 'process', query_only):
            for seed in SEEDS:
                initial, adaptive, trials_off, frozen = experiment(seed)
                for sid in ('X', 'Y'):
                    self.assertEqual(initial[sid][0][0], 'engage')
                    expected = SHORT if sid == 'X' else {'engage'}
                    opposite = {'engage'} if sid == 'X' else SHORT
                    self.assertTrue(all(a in expected for a, _ in initial[sid][-20:]))
                    self.assertTrue(all(a in opposite for a, _ in adaptive[sid][-20:]))
                    self.assertEqual(adaptive[sid][0], trials_off[sid][0])
                    self.assertEqual(adaptive[sid][0], frozen[sid][0])
                    self.assertFalse(any(map(successful, frozen[sid][-20:])))
                self.assertLess(sum(map(successful, trials_off['Y'][-20:])), 20)

    def test_without_session_boundary(self):
        core = SocialCore(seed=42)
        phase(core)
        self.assertTrue(core.field.active)
        for rows in phase(core, reverse=True).values():
            self.assertTrue(all(map(successful, rows[-20:])))
        self.assertFalse(core.memory.fast or core.memory.archive)

    def test_stagnation_progress_and_personal_credit(self):
        c = SocialCore()
        c.process(packet())
        prior = c.memory.speakers['A'].pending_turn
        self.assertIsNone(c.field.prev_delta)
        c.process(packet(sid='B'))
        self.assertIsNone(c.field.prev_delta)
        self.assertIs(c.memory.speakers['A'].pending_turn, prior)
        c.process(packet('Помоги, пожалуйста'))  # same grammar as REQUEST
        self.assertAlmostEqual(c.field.prev_delta, -EFFORT['engage'])
        c.process(packet(CONTINUE, 'B'))
        self.assertGreater(c.field.prev_delta, 0)
        self.assertEqual(c.memory.speakers['A'].turns, 2)

    def test_risk_changes_and_override(self):
        c = SocialCore()
        c.process(packet())
        c.process(packet(ESCALATE))
        self.assertLess(c.field.prev_delta, -EFFORT['engage'])
        c.process(packet(CONTINUE))
        self.assertGreater(c.field.prev_delta, 0)
        _, token = c.process_with_token(packet(sid='B'))
        speaker = c.memory.speakers['B']
        keys = speaker.pending_turn.keys
        fb = dict(speaker_id='B', channel='feedback', action_token=token, benefit=1, harm=0)
        with self.assertRaises(ValueError):
            c.process(dict(fb, action_token='invalid'))
        self.assertIsNotNone(speaker.pending_turn)
        c.process(fb)
        self.assertIsNone(speaker.pending_turn)
        weights = [c.field.plastic[k].weight for k in keys]
        c.process(packet(ESCALATE, 'B'))
        self.assertIsNone(c.field.prev_delta)
        self.assertEqual(weights, [c.field.plastic[k].weight for k in keys])
        with self.assertRaises(ValueError):
            c.process(fb)

    def test_new_session_clears_pending_turn(self):
        c = SocialCore()
        c.process(packet())
        c.new_session('A')
        c.process(packet())
        self.assertIsNone(c.field.prev_delta)


class GrowthTests(unittest.TestCase):
    def build(self, contexts, reinforce):
        c = SocialCore()
        f = c.field

        def turn(i):
            c.process(dict(speaker_id='A', features={'intent':'normal', 'topic':i}))
            self.assertLessEqual(c.memory.peak, 200)
            self.assertLessEqual(len(f.active), 800)
            self.assertLessEqual(len(f.plastic), f.plastic_capacity)
            self.assertEqual(f.plastic_capacity, 1000 - len(f.active))
            self.assertGreaterEqual(f.plastic_capacity, 200)

        self.assertEqual(f.plastic_capacity, 1000)
        for i in range(contexts):
            turn(i)
        self.assertEqual((len(f.active), len(f.plastic)), (0, 2*contexts))
        # Revisit pairs of safe, distinct topics. No scores, manual promotion or feedback.
        for i in range(0, reinforce, 2):
            for _ in range(10):
                turn(i)
                turn((i+1) % reinforce)
        turn(reinforce)
        self.assertEqual(len(f.active), 2*reinforce)
        self.assertEqual(f.pruned, 0)
        return c

    def test_growth_from_empty_to_full(self):
        c = self.build(500, 400)
        self.assertEqual(len(c.field.plastic), 200)
        for i in range(100):
            c.process(dict(speaker_id='A', features={'intent':'normal', 'topic':500+i}))
            self.assertLessEqual(len(c.field.active), 800)
            self.assertLessEqual(len(c.field.plastic), c.field.plastic_capacity)
        self.assertGreater(c.field.pruned, 0)

    def test_young_snapshot_and_limits(self):
        c = self.build(225, 25)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'young.json'
            c.save(path)
            restored = SocialCore.load(path)
            self.assertEqual(restored.field.active, c.field.active)
            self.assertEqual(restored.field.plastic, c.field.plastic)
            self.assertEqual((len(restored.field.plastic), restored.field.plastic_capacity), (400, 950))
            self.assertIsNone(restored.memory.speakers['A'].pending_turn)
            data = json.loads(path.read_bytes())
            self.assertEqual(data['version'], 14)
            for active, plastic in [(801, 0), (50, 951), (0, 1001)]:
                data['field']['parameters'] = [
                    [digest(i), 'engage', dict(zone='active' if i < active else 'plastic',
                                               weight=.2, heat=1., age=0)]
                    for i in range(active + plastic)]
                del data['checksum']
                data['checksum'] = sha256(encode(data)).hexdigest()
                path.write_bytes(encode(data))
                with self.assertRaises(ValueError):
                    SocialCore.load(path)

    def test_load_v13_with_trained_field(self):
        c = self.build(30, 10)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'old.json'
            c.save(path)
            data = json.loads(path.read_bytes())
            data['version'] = 13
            del data['checksum']
            data['checksum'] = sha256(encode(data)).hexdigest()
            path.write_bytes(encode(data))
            loaded = SocialCore.load(path)
            self.assertEqual(loaded.field.active, c.field.active)
            self.assertEqual(loaded.field.plastic, c.field.plastic)
            self.assertEqual(loaded.field.plastic_capacity, 980)
